import numpy as np
import pandas as pd

import joblib

from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, root_mean_squared_error

from tensordict import TensorDict
import torch
import torch.nn as nn
import torch.optim as optim

from torch.utils.data import DataLoader

import xgboost as xgb

import os
import random

# Seed Information
def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)

    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

    # Makes many operations deterministic
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

# LSTM Model
class WeatherRNN(nn.Module):
    def __init__(self, RNN_HIDDEN=32, NN_HIDDEN=64):
        super().__init__()
        self.rnn = nn.LSTM(input_size=4, hidden_size=RNN_HIDDEN, batch_first=True)
        self.fc = nn.Sequential(
            nn.Linear(RNN_HIDDEN + 2, NN_HIDDEN),
            nn.ReLU(),
            nn.Linear(NN_HIDDEN, NN_HIDDEN),
            nn.ReLU(),
            nn.Linear(NN_HIDDEN, 2)
        )

    def forward(self, x: TensorDict):
        _, (rnn_output, _) = self.rnn(x["lag_features"]) # (batch_size, 6, 4) -> (1, batch_size, RNN_HIDDEN)
        fc_input = torch.concat((rnn_output[-1], x["fourier"]), axis=-1)
        fc_output = self.fc(fc_input)
        return fc_output

# Additional Metrics
def mean_error(true_y:np.ndarray, pred_y:np.ndarray):
    return (pred_y - true_y).mean(axis=0)

# Training Models
def train_persistence(train_df):
    tmp_df = train_df.copy(deep=True)
    predicted_df = tmp_df[["TMAX_lag1", "TMIN_lag1"]].rename(columns={"TMAX_lag1": "TMAX", "TMIN_lag1": "TMIN"})

    # POTENTIAL ISSUE: This score is generated from the same processed dataset used
    # to create the lag. Persistence itself is not trained, but keep it separate from
    # held-out model results to avoid combining in-sample and out-of-sample metrics.
    mae_scores = list(mean_absolute_error(train_df[["TMAX", "TMIN"]].values, predicted_df.values, multioutput="raw_values"))
    rmse_scores = list(root_mean_squared_error(train_df[["TMAX", "TMIN"]].values, predicted_df.values, multioutput="raw_values"))
    me_scores = list(mean_error(train_df[["TMAX", "TMIN"]].values, predicted_df.values))

    final_metrics = {
        'MAE': {"TMAX": mae_scores[0], "TMIN": mae_scores[1]},
        'RMSE': {"TMAX": rmse_scores[0], "TMIN": rmse_scores[1]},
        'ME': {"TMAX": me_scores[0], "TMIN": me_scores[1]},
    }

    return final_metrics


def train_climatological(train_df, SAVED_MODEL_PATH):
    tmp_df = train_df.copy(deep=True)
    tmp_df["DATE_OF_YEAR"] = train_df.index.strftime('%j').astype(int)
    # POTENTIAL ISSUE: This mean is computed over every row, including the row whose
    # target is later scored. It is an in-sample climatology unless training splits
    # by date and the artifact is built only from the training portion.
    climatological_model = tmp_df.groupby(by="DATE_OF_YEAR")[["TMAX", "TMIN"]].mean()

    os.makedirs(os.path.join(SAVED_MODEL_PATH, 'climatological'), exist_ok=True)
    climatological_model.to_csv(os.path.join(SAVED_MODEL_PATH, 'climatological', r'climatological_model.csv'))

    predicted_df = tmp_df[["DATE_OF_YEAR"]].join(climatological_model, on="DATE_OF_YEAR")[["TMAX", "TMIN"]]

    mae_scores = list(mean_absolute_error(train_df.values, predicted_df.values, multioutput="raw_values"))
    rmse_scores = list(root_mean_squared_error(train_df.values, predicted_df.values, multioutput="raw_values"))
    me_scores = list(mean_error(train_df.values, predicted_df.values))

    final_metrics = {
        'MAE': {"TMAX": mae_scores[0], "TMIN": mae_scores[1]},
        'RMSE': {"TMAX": rmse_scores[0], "TMIN": rmse_scores[1]},
        'ME': {"TMAX": me_scores[0], "TMIN": me_scores[1]},
    }

    return final_metrics

def train_linear(train_df, SAVED_MODEL_PATH, MEAN_TEMP, STD_TEMP):
    linear_train_X, linear_train_y = train_df.drop(columns=["TMAX", "TMIN"]).values, train_df[["TMAX", "TMIN"]].values

    # POTENTIAL ISSUE: This fit and both reported scores use linear_train_X/y; no
    # chronological holdout is retained. The resulting metrics are training metrics.
    linear_model = LinearRegression()
    linear_model.fit(linear_train_X, linear_train_y)

    artifact = {
        'model': linear_model,
        'features': list(train_df.drop(columns=["TMAX", "TMIN"]).columns),
        'targets': ["TMAX", "TMIN"],
    }

    os.makedirs(os.path.join(SAVED_MODEL_PATH, 'linear'), exist_ok=True)
    joblib.dump(artifact, os.path.join(SAVED_MODEL_PATH, 'linear', r'linear_model.joblib'))
    
    linear_normalized_predictions = linear_model.predict(linear_train_X)

    linear_unnormalized_predictions = linear_normalized_predictions*STD_TEMP.values + MEAN_TEMP.values
    linear_unnormalized_y = linear_train_y*STD_TEMP.values + MEAN_TEMP.values

    mae_scores = list(mean_absolute_error(linear_unnormalized_y, linear_unnormalized_predictions, multioutput="raw_values"))
    rmse_scores = list(root_mean_squared_error(linear_unnormalized_y, linear_unnormalized_predictions, multioutput="raw_values"))
    me_scores = list(mean_error(linear_unnormalized_y, linear_unnormalized_predictions))

    final_metrics = {
        'MAE': {"TMAX": mae_scores[0], "TMIN": mae_scores[1]},
        'RMSE': {"TMAX": rmse_scores[0], "TMIN": rmse_scores[1]},
        'ME': {"TMAX": me_scores[0], "TMIN": me_scores[1]},
    }

    return final_metrics
    
def train_xgboost(train_df, SAVED_MODEL_PATH, MEAN_TEMP, STD_TEMP, SEED):
    xgboost_train_X, xgboost_train_y = train_df.drop(columns=["TMAX", "TMIN"]), train_df[["TMAX", "TMIN"]]

    MODEL_PARAMS = {
        'colsample_bytree': 1.0,
        'gamma': 0,
        'learning_rate': 0.1,
        'max_depth': 3,
        'n_estimators': 200,
        'subsample': 1.0,
        'random_state': SEED
    }

    xgboost_model = xgb.XGBRegressor(**MODEL_PARAMS)
    # POTENTIAL ISSUE: Training and scoring below use the same rows. Add chronological
    # validation/test data if these figures are intended to measure generalization.
    xgboost_model.fit(xgboost_train_X, xgboost_train_y)

    os.makedirs(os.path.join(SAVED_MODEL_PATH, 'xgboost'), exist_ok=True)
    xgboost_model.save_model(os.path.join(SAVED_MODEL_PATH, 'xgboost', 'xgbregressor_model.json'))

    xgboost_normalized_predictions = xgboost_model.predict(xgboost_train_X)
    xgboost_unnormalized_predictions = xgboost_normalized_predictions*STD_TEMP.values + MEAN_TEMP.values
    xgboost_unnormalized_y = xgboost_train_y*STD_TEMP.values + MEAN_TEMP.values

    mae_scores = list(mean_absolute_error(xgboost_unnormalized_y.values, xgboost_unnormalized_predictions, multioutput="raw_values"))
    rmse_scores = list(root_mean_squared_error(xgboost_unnormalized_y.values, xgboost_unnormalized_predictions, multioutput="raw_values"))
    me_scores = list(mean_error(xgboost_unnormalized_y.values, xgboost_unnormalized_predictions))

    final_metrics = {
        'MAE': {"TMAX": mae_scores[0], "TMIN": mae_scores[1]},
        'RMSE': {"TMAX": rmse_scores[0], "TMIN": rmse_scores[1]},
        'ME': {"TMAX": me_scores[0], "TMIN": me_scores[1]},
    }
    
    return final_metrics

def train_lstm(train_dataset, SAVED_MODEL_PATH, MEAN_TEMP, STD_TEMP):
    def train_one_epoch(model, loss_fn:nn.Module, device:torch.Device, dataloader:DataLoader, optimizer:torch.optim.Optimizer):
        model.train()

        running_loss = 0
        all_predicted_temps = []
        all_true_temps = []
        for index, batch in enumerate(dataloader):
            batch = batch.to(device)
            
            optimizer.zero_grad()
            
            temp_predictions = model(batch)
            loss_value = loss_fn(temp_predictions, batch["target"])
            loss_value.backward()

            optimizer.step()
            running_loss += loss_value.item()*batch.size(0)

            all_predicted_temps.append(temp_predictions)
            all_true_temps.append(batch["target"])

        all_predicted_temps = torch.concat(all_predicted_temps, axis=0).detach().numpy()
        all_true_temps = torch.concat(all_true_temps, axis=0).detach().numpy()

        all_predicted_temps = (all_predicted_temps*STD_TEMP.values) + MEAN_TEMP.values
        all_true_temps = (all_true_temps*STD_TEMP.values) + MEAN_TEMP.values

        return {
            "MAE": list(mean_absolute_error(all_true_temps, all_predicted_temps, multioutput="raw_values")),
            "RMSE": list(root_mean_squared_error(all_true_temps, all_predicted_temps, multioutput="raw_values")),
            "ME": list(mean_error(all_true_temps, all_predicted_temps)),
            "running_loss": float(running_loss/len(dataloader.dataset))
        }

    def evaluate_model(model, loss_fn:nn.Module, device:torch.Device, dataloader:DataLoader):
        model.eval()
        total_loss = 0
        all_predicted_temps = []
        all_true_temps = []

        with torch.no_grad():
            for index, batch in enumerate(dataloader):
                batch = batch.to(device)

                temp_predictions = model(batch)
                loss_value = loss_fn(temp_predictions, batch["target"])

                total_loss += loss_value.item()*batch.size(0)
                all_predicted_temps.append(temp_predictions)
                all_true_temps.append(batch["target"])

        all_predicted_temps = torch.concat(all_predicted_temps, axis=0).detach().numpy()
        all_true_temps = torch.concat(all_true_temps, axis=0).detach().numpy()

        all_predicted_temps = (all_predicted_temps*STD_TEMP.values) + MEAN_TEMP.values
        all_true_temps = (all_true_temps*STD_TEMP.values) + MEAN_TEMP.values

        mae_scores = list(mean_absolute_error(all_true_temps, all_predicted_temps, multioutput="raw_values"))
        rmse_scores = list(root_mean_squared_error(all_true_temps, all_predicted_temps, multioutput="raw_values"))
        me_scores = list(mean_error(all_true_temps, all_predicted_temps))
    
        final_metrics = {
            'MAE': {"TMAX": mae_scores[0], "TMIN": mae_scores[1]},
            'RMSE': {"TMAX": rmse_scores[0], "TMIN": rmse_scores[1]},
            'ME': {"TMAX": me_scores[0], "TMIN": me_scores[1]},
        }

        return final_metrics
    
    BATCH_SIZE = 64
    EPOCHS = 15

    RNN_HIDDEN=128
    NN_HIDDEN=32
    LEARNING_RATE=0.001

    device = torch.device(torch.accelerator.current_accelerator() if torch.accelerator.is_available() else "cpu")

    rnn_model = WeatherRNN(RNN_HIDDEN, NN_HIDDEN).to(device)
    loss_fn = nn.MSELoss()
    optimizer = optim.Adam(rnn_model.parameters(), lr=LEARNING_RATE)

    train_dataloader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True)

    # POTENTIAL ISSUE: EPOCHS and DataLoader are used for in-sample training and the
    # final metrics are evaluated on that same dataset. Shuffle only randomizes batch
    # order; it does not create a held-out test set.
    for epoch_index in range(EPOCHS):
        train_one_epoch(rnn_model, loss_fn, device, train_dataloader, optimizer)

    os.makedirs(os.path.join(SAVED_MODEL_PATH, 'lstm'), exist_ok=True)
    torch.save(rnn_model.state_dict(), os.path.join(SAVED_MODEL_PATH, 'lstm', "lstm_model.pt"))

    final_metrics = evaluate_model(rnn_model, loss_fn, device, train_dataloader)

    return final_metrics