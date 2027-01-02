from .dataset_preprocessing import *
from .training_functions import *
from .model_wrappers import PersistenceModel, ClimatologicalModel, LinearModel, XGBoostModel, LSTMModel
from ..db.database_models import ActualWeather, NOAAInputs, ModelPredictions, ModelTypes
from ..db.session import SessionLocal

import joblib

from sqlalchemy import select, insert, text

import numpy as np
import pandas as pd
import xgboost as xgb

from datetime import datetime
import json
import math
import os
import sys
import random

SAVED_MODEL_PATH = r'./artifacts'
SEED = 0

def main() -> None:
    set_seed(SEED)

    os.makedirs(SAVED_MODEL_PATH, exist_ok=True)

    raw_ghcnd = pd.read_csv(r'./data/raw/GHCND_1980_to_2026.csv', low_memory=False)
    raw_ghcnd["DATE"] = pd.to_datetime(raw_ghcnd["DATE"])
    raw_ghcnd = raw_ghcnd[raw_ghcnd.DATE.lt('2026-01-01')]

    MEAN_TEMP = raw_ghcnd[["TMAX", "TMIN"]].mean()
    STD_TEMP = raw_ghcnd[["TMAX", "TMIN"]].std()

    print("Processing Datasets")
    print(f"- Start Date: {min(raw_ghcnd['DATE'])}")
    print(f"- End Date: {max(raw_ghcnd['DATE'])}")

    persistence_train_set = persistence_ghcnd_dataset(raw_ghcnd)
    print("- Completed Persistence")

    climatological_train_set = climatological_ghcnd_dataset(raw_ghcnd)
    print("- Completed Climatology")
    
    linear_train_set = linear_ghcnd_dataset(raw_ghcnd, MEAN_TEMP=MEAN_TEMP, STD_TEMP=STD_TEMP)
    print("- Completed Linear")
    
    xgboost_train_set = xgboost_ghcnd_dataset(raw_ghcnd, MEAN_TEMP=MEAN_TEMP, STD_TEMP=STD_TEMP)
    print("- Completed XGBoost")

    lstm_train_set = RNN_GHCND_Dataset(raw_ghcnd, MEAN_TEMP=MEAN_TEMP, STD_TEMP=STD_TEMP)
    print("- Completed LSTM\n")

    print("Training Models")

    persistence_metrics = train_persistence(persistence_train_set)
    print("- Completed Persistence (Nothing to Save)")

    climatological_metrics = train_climatological(climatological_train_set, SAVED_MODEL_PATH=SAVED_MODEL_PATH)
    print("- Completed Climatology")

    linear_metrics = train_linear(linear_train_set, SAVED_MODEL_PATH=SAVED_MODEL_PATH, MEAN_TEMP=MEAN_TEMP, STD_TEMP=STD_TEMP)
    print("- Completed Linear")

    xgboost_metrics = train_xgboost(xgboost_train_set, SAVED_MODEL_PATH=SAVED_MODEL_PATH, MEAN_TEMP=MEAN_TEMP, STD_TEMP=STD_TEMP, SEED=SEED)
    print("- Completed XGBoost")

    lstm_metrics = train_lstm(lstm_train_set, SAVED_MODEL_PATH=SAVED_MODEL_PATH, MEAN_TEMP=MEAN_TEMP, STD_TEMP=STD_TEMP)
    print("- Completed LSTM\n")

    print("Results:")
    print(f"|{"Model":^18}|{"TMAX MAE":^16}|{"TMIN MAE":^16}|{"TMAX RMSE":^16}|{"TMIN RMSE":^16}|{"TMAX ME":^16}|{"TMIN ME":^16}|")
    print("-"*122)
    print(f"|{"Persistence":^18}|{persistence_metrics["MAE"]["TMAX"]:^16.4e}|{persistence_metrics["MAE"]["TMIN"]:^16.4e}|{persistence_metrics["RMSE"]["TMAX"]:^16.4e}|{persistence_metrics["RMSE"]["TMIN"]:^16.4e}|{persistence_metrics["ME"]["TMAX"]:^16.4e}|{persistence_metrics["ME"]["TMIN"]:^16.4e}|")
    print(f"|{"Climatological":^18}|{climatological_metrics["MAE"]["TMAX"]:^16.4e}|{climatological_metrics["MAE"]["TMIN"]:^16.4e}|{climatological_metrics["RMSE"]["TMAX"]:^16.4e}|{climatological_metrics["RMSE"]["TMIN"]:^16.4e}|{climatological_metrics["ME"]["TMAX"]:^16.4e}|{climatological_metrics["ME"]["TMIN"]:^16.4e}|")
    print(f"|{"Linear":^18}|{linear_metrics["MAE"]["TMAX"]:^16.4e}|{linear_metrics["MAE"]["TMIN"]:^16.4e}|{linear_metrics["RMSE"]["TMAX"]:^16.4e}|{linear_metrics["RMSE"]["TMIN"]:^16.4e}|{linear_metrics["ME"]["TMAX"]:^16.4e}|{linear_metrics["ME"]["TMIN"]:^16.4e}|")
    print(f"|{"XGBoost":^18}|{xgboost_metrics["MAE"]["TMAX"]:^16.4e}|{xgboost_metrics["MAE"]["TMIN"]:^16.4e}|{xgboost_metrics["RMSE"]["TMAX"]:^16.4e}|{xgboost_metrics["RMSE"]["TMIN"]:^16.4e}|{xgboost_metrics["ME"]["TMAX"]:^16.4e}|{xgboost_metrics["ME"]["TMIN"]:^16.4e}|")
    print(f"|{"LSTM":^18}|{lstm_metrics["MAE"]["TMAX"]:^16.4e}|{lstm_metrics["MAE"]["TMIN"]:^16.4e}|{lstm_metrics["RMSE"]["TMAX"]:^16.4e}|{lstm_metrics["RMSE"]["TMIN"]:^16.4e}|{lstm_metrics["ME"]["TMAX"]:^16.4e}|{lstm_metrics["ME"]["TMIN"]:^16.4e}|")

    with open(os.path.join(SAVED_MODEL_PATH, "metadata.json"), 'w+') as fp:
        metadata_json = {
            "MEAN_TEMP": dict(MEAN_TEMP),
            "STD_TEMP": dict(STD_TEMP),
            "timestamp": datetime.now().isoformat(),
            "results": {
                "persistence": None,
                "climatological": climatological_metrics,
                "linear": linear_metrics,
                "xgboost": xgboost_metrics,
                "lstm": lstm_metrics,
            }
        }

        json.dump(metadata_json, fp)

def calculate_mae(model_predictions: list[ModelPredictions], actual_temps:list[ActualWeather]):
    tmax_absolute_errors = []
    tmin_absolute_errors = []
    
    for predicted_temp, actual_temp in zip(model_predictions, actual_temps):
        tmax_absolute_errors.append(abs(predicted_temp.pred_tmax - actual_temp.tmax))
        tmin_absolute_errors.append(abs(predicted_temp.pred_tmin - actual_temp.tmin))
    
    assert len(tmax_absolute_errors) > 0 and len(tmin_absolute_errors) > 0 and len(model_predictions) == len(actual_temps)
    
    return {
        "TMAX": sum(tmax_absolute_errors)/len(tmax_absolute_errors),
        "TMIN": sum(tmin_absolute_errors)/len(tmin_absolute_errors)
    }

def calculate_rmse(model_predictions: list[ModelPredictions], actual_temps:list[ActualWeather]):
    tmax_squared_errors = []
    tmin_squared_errors = []
    for predicted_temp, actual_temp in zip(model_predictions, actual_temps):
        tmax_squared_errors.append((predicted_temp.pred_tmax - actual_temp.tmax)**2)
        tmin_squared_errors.append((predicted_temp.pred_tmin - actual_temp.tmin)**2)
    
    assert len(tmax_squared_errors) > 0 and len(tmin_squared_errors) > 0 and len(model_predictions) == len(actual_temps)
    
    return {
        "TMAX": math.sqrt(sum(tmax_squared_errors)/len(tmax_squared_errors)),
        "TMIN": math.sqrt(sum(tmin_squared_errors)/len(tmin_squared_errors))
    }

def calculate_me(model_predictions: list[ModelPredictions], actual_temps:list[ActualWeather]):
    tmax_errors = []
    tmin_errors = []
    for predicted_temp, actual_temp in zip(model_predictions, actual_temps):
        tmax_errors.append((predicted_temp.pred_tmax - actual_temp.tmax))
        tmin_errors.append((predicted_temp.pred_tmin - actual_temp.tmin))
    
    assert len(tmax_errors) > 0 and len(tmin_errors) > 0 and len(model_predictions) == len(actual_temps)
    
    return {
        "TMAX": (sum(tmax_errors)/len(tmax_errors)),
        "TMIN": (sum(tmin_errors)/len(tmin_errors))
    }

def evaluate_models():
    with open(r'./artifacts/metadata.json', 'r') as fp:
        data = json.load(fp)
        MEAN_TEMP = data['MEAN_TEMP']
        STD_TEMP = data['STD_TEMP']
    
    with SessionLocal() as session:
        stmt = select(NOAAInputs, ActualWeather).join(ActualWeather, NOAAInputs.date_est == ActualWeather.date_est)
        db_output = session.execute(stmt).all()

    noaa_inputs = []
    actual_temps = []
    for noaa_inputs_row, actual_temps_row in db_output:
        noaa_inputs.append(noaa_inputs_row)
        actual_temps.append(actual_temps_row)

    print("Dataset Specs")
    print(f"- # of NOAA Inputs: {len(noaa_inputs)}")
    print(f"- # of Recorded Temps: {len(actual_temps)}")

    print("\nPersistence Baseline Predictions:")
    start_time = datetime.now()

    persistence_model = PersistenceModel()
    persistence_output = persistence_model.forecast(noaa_inputs)
    persistence_metrics = {}
    persistence_metrics["MAE"] = calculate_mae(persistence_output, actual_temps)
    persistence_metrics["RMSE"] = calculate_rmse(persistence_output, actual_temps)
    persistence_metrics["ME"] = calculate_me(persistence_output, actual_temps)

    end_time = datetime.now()

    print(f"Time Length: {(end_time - start_time).total_seconds()}s")
    print(f"MAE:")
    print(f"- TMAX: {persistence_metrics["MAE"]["TMAX"]}")
    print(f"- TMIN: {persistence_metrics["MAE"]["TMIN"]}")

    print(f"RMSE:")
    print(f"- TMAX: {persistence_metrics["RMSE"]["TMAX"]}")
    print(f"- TMIN: {persistence_metrics["RMSE"]["TMIN"]}")

    print(f"ME:")
    print(f"- TMAX: {persistence_metrics["ME"]["TMAX"]}")
    print(f"- TMIN: {persistence_metrics["ME"]["TMIN"]}")

    print("\nClimatological Baseline Predictions:")
    start_time = datetime.now()

    climatological_url = os.path.join(SAVED_MODEL_PATH, r'climatological/climatological_model.csv')
    climatological_model = ClimatologicalModel(climatological_url)
    climatological_output = climatological_model.forecast(noaa_inputs)
    climatological_metrics = {}
    climatological_metrics["MAE"] = calculate_mae(climatological_output, actual_temps)
    climatological_metrics["RMSE"] = calculate_rmse(climatological_output, actual_temps)
    climatological_metrics["ME"] = calculate_me(climatological_output, actual_temps)

    end_time = datetime.now()
    print(f"Time Length: {(end_time - start_time).total_seconds()}s")

    print(f"MAE:")
    print(f"- TMAX: {climatological_metrics["MAE"]["TMAX"]}")
    print(f"- TMIN: {climatological_metrics["MAE"]["TMIN"]}")

    print(f"RMSE:")
    print(f"- TMAX: {climatological_metrics["RMSE"]["TMAX"]}")
    print(f"- TMIN: {climatological_metrics["RMSE"]["TMIN"]}")

    print(f"ME:")
    print(f"- TMAX: {climatological_metrics["ME"]["TMAX"]}")
    print(f"- TMIN: {climatological_metrics["ME"]["TMIN"]}")

    print("\nLinear Model Predictions:")
    start_time = datetime.now()

    linear_url = os.path.join(SAVED_MODEL_PATH, r'linear/linear_model.joblib')
    linear_model = LinearModel(linear_url, MEAN_TEMP=MEAN_TEMP, STD_TEMP=STD_TEMP)
    linear_output = linear_model.forecast(noaa_inputs)
    linear_metrics = {}
    linear_metrics["MAE"] = calculate_mae(linear_output, actual_temps)
    linear_metrics["RMSE"] = calculate_rmse(linear_output, actual_temps)
    linear_metrics["ME"] = calculate_me(linear_output, actual_temps)

    end_time = datetime.now()
    print(f"Time Length: {(end_time - start_time).total_seconds()}s")
    print(f"MAE:")
    print(f"- TMAX: {linear_metrics["MAE"]["TMAX"]}")
    print(f"- TMIN: {linear_metrics["MAE"]["TMIN"]}")

    print(f"RMSE:")
    print(f"- TMAX: {linear_metrics["RMSE"]["TMAX"]}")
    print(f"- TMIN: {linear_metrics["RMSE"]["TMIN"]}")

    print(f"ME:")
    print(f"- TMAX: {linear_metrics["ME"]["TMAX"]}")
    print(f"- TMIN: {linear_metrics["ME"]["TMIN"]}")

    print("\nXGBoost Model Predictions:")
    start_time = datetime.now()

    xgboost_url = os.path.join(SAVED_MODEL_PATH, r'xgboost/xgbregressor_model.json')
    xgboost_model = XGBoostModel(xgboost_url, MEAN_TEMP=MEAN_TEMP, STD_TEMP=STD_TEMP)
    xgboost_output = xgboost_model.forecast(noaa_inputs)
    
    xgboost_metrics = {}
    xgboost_metrics["MAE"] = calculate_mae(xgboost_output, actual_temps)
    xgboost_metrics["RMSE"] = calculate_rmse(xgboost_output, actual_temps)
    xgboost_metrics["ME"] = calculate_me(xgboost_output, actual_temps)

    end_time = datetime.now()
    print(f"Time Length: {(end_time - start_time).total_seconds()}s")
    print(f"MAE:")
    print(f"- TMAX: {xgboost_metrics["MAE"]["TMAX"]}")
    print(f"- TMIN: {xgboost_metrics["MAE"]["TMIN"]}")

    print(f"RMSE:")
    print(f"- TMAX: {xgboost_metrics["RMSE"]["TMAX"]}")
    print(f"- TMIN: {xgboost_metrics["RMSE"]["TMIN"]}")

    print(f"ME:")
    print(f"- TMAX: {xgboost_metrics["ME"]["TMAX"]}")
    print(f"- TMIN: {xgboost_metrics["ME"]["TMIN"]}")
    

    print("\nLSTM Model Predictions:")
    start_time = datetime.now()

    lstm_url = os.path.join(SAVED_MODEL_PATH, r'lstm/lstm_model.pt')
    lstm_model = LSTMModel(lstm_url, MEAN_TEMP=MEAN_TEMP, STD_TEMP=STD_TEMP)
    lstm_output = lstm_model.forecast(noaa_inputs)
    lstm_metrics = {}
    lstm_metrics["MAE"] = calculate_mae(lstm_output, actual_temps)
    lstm_metrics["RMSE"] = calculate_rmse(lstm_output, actual_temps)
    lstm_metrics["ME"] = calculate_me(lstm_output, actual_temps)

    end_time = datetime.now()
    print(f"Time Length: {(end_time - start_time).total_seconds()}s")
    print(f"MAE:")
    print(f"- TMAX: {lstm_metrics["MAE"]["TMAX"]}")
    print(f"- TMIN: {lstm_metrics["MAE"]["TMIN"]}")

    print(f"RMSE:")
    print(f"- TMAX: {lstm_metrics["RMSE"]["TMAX"]}")
    print(f"- TMIN: {lstm_metrics["RMSE"]["TMIN"]}")

    print(f"ME:")
    print(f"- TMAX: {lstm_metrics["ME"]["TMAX"]}")
    print(f"- TMIN: {lstm_metrics["ME"]["TMIN"]}")

def add_in_missing_predictions():
    with open(r'./artifacts/metadata.json', 'r') as fp:
        data = json.load(fp)
        MEAN_TEMP = data['MEAN_TEMP']
        STD_TEMP = data['STD_TEMP']
    
    with SessionLocal() as session:
        all_worked_inputs = select(ModelPredictions.input_id).scalar_subquery()
        stmt = select(NOAAInputs).where(NOAAInputs.input_id.not_in(all_worked_inputs))

        all_missing_inputs = session.scalars(stmt).all()

    if (len(all_missing_inputs) <= 0):
        print("No Predictions Are Missing")
        sys.exit(0)

    print("All Missing Prediction Rows")
    for noaa_row in all_missing_inputs:
        print(f"- Input Id: {noaa_row.input_id}; Date: {noaa_row.date_est}")

    # Run Model Inference
    persistence_model = PersistenceModel()
    persistence_output = persistence_model.forecast(all_missing_inputs)

    climatological_url = os.path.join(SAVED_MODEL_PATH, r'climatological/climatological_model.csv')
    climatological_model = ClimatologicalModel(climatological_url)
    climatological_output = climatological_model.forecast(all_missing_inputs)
    
    linear_url = os.path.join(SAVED_MODEL_PATH, r'linear/linear_model.joblib')
    linear_model = LinearModel(linear_url, MEAN_TEMP=MEAN_TEMP, STD_TEMP=STD_TEMP)
    linear_output = linear_model.forecast(all_missing_inputs)
    
    xgboost_url = os.path.join(SAVED_MODEL_PATH, r'xgboost/xgbregressor_model.json')
    xgboost_model = XGBoostModel(xgboost_url, MEAN_TEMP=MEAN_TEMP, STD_TEMP=STD_TEMP)
    xgboost_output = xgboost_model.forecast(all_missing_inputs)

    lstm_url = os.path.join(SAVED_MODEL_PATH, r'lstm/lstm_model.pt')
    lstm_model = LSTMModel(lstm_url, MEAN_TEMP=MEAN_TEMP, STD_TEMP=STD_TEMP)
    lstm_output = lstm_model.forecast(all_missing_inputs)

    all_outputs = persistence_output + climatological_output + linear_output + xgboost_output + lstm_output

    # Insert Information
    with SessionLocal() as session:
        session.add_all(all_outputs)
        session.flush()
        session.commit()