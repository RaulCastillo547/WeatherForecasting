import numpy as np
import pandas as pd
from matplotlib import pyplot as plt

import torch
import torch.nn as nn
from tensordict import TensorDict

import xgboost as xgb

from datetime import date, timedelta, datetime, time, timezone
import math
import joblib
import json
from zoneinfo import ZoneInfo

from ..db.database_models import NOAAInputs, ModelPredictions, ModelTypes

# Fourier Feature Classes
def fourier_sin(date_feature: date):
    return math.sin(2*math.pi*(int(date_feature.strftime('%j')) - 1)/365)

def fourier_cos(date_feature: date):
    return math.cos(2*math.pi*(int(date_feature.strftime('%j')) - 1)/365)

# Parent Class
class BaseModel():
    def __init__(self):
        pass

    def forecast(self, input_rows: list[NOAAInputs]) -> list[ModelPredictions]:
        return []

# Persistence
class PersistenceModel(BaseModel):
    def __init__(self):
        self.model_name = ModelTypes.PERSISTENCE
    def forecast(self, input_rows: list[NOAAInputs]) -> list[ModelPredictions]:
        output = []
        for noaa_row in input_rows:
            # POTENTIAL ISSUE: This assumes tmax_lag1/tmin_lag1 are valid observations
            # exactly one calendar day before date_est. Preserve a date check because
            # missing API readings or stale/sentinel values would otherwise look like
            # plausible persistence predictions.
            output.append(ModelPredictions(
                model_type=self.model_name,
                pred_tmax=noaa_row.tmax_lag1,
                pred_tmin=noaa_row.tmin_lag1,
                input_id = noaa_row.input_id
            ))

        return output

# Climatological
class ClimatologicalModel(BaseModel):
    def __init__(self, model_url):
        self.model_name = ModelTypes.CLIMATOLOGICAL
        self.climatological_csv = pd.read_csv(model_url).set_index("DATE_OF_YEAR")
    
    def forecast(self, input_rows: list[NOAAInputs]) -> list[ModelPredictions]:
        output = []
        for noaa_row in input_rows:
            day_of_the_year = int(noaa_row.date_est.strftime('%j'))
            output.append(ModelPredictions(
                model_type=self.model_name,
                input_id=noaa_row.input_id,
                pred_tmax=self.climatological_csv.loc[day_of_the_year, 'TMAX'].item(),
                pred_tmin=self.climatological_csv.loc[day_of_the_year, 'TMIN'].item()
            ))
        return output

# Linear
class LinearModel(BaseModel):
    def __init__(self, model_url, MEAN_TEMP, STD_TEMP):
        self.model_name = ModelTypes.LINEAR
        self.model_data = joblib.load(model_url)
        self.MEAN_TEMP = MEAN_TEMP
        self.STD_TEMP = STD_TEMP
    
    def forecast(self, input_rows: list[NOAAInputs]) -> list[ModelPredictions]:
        input_data = {
            'TMAX_lag1': [],
            'TMIN_lag1': [],
            
            'TMAX_lag2': [],
            'TMIN_lag2': [],

            'TMAX_lag3': [],
            'TMIN_lag3': [],

            'TMAX_lag4': [],
            'TMIN_lag4': [],
            
            'TMAX_lag5': [],
            'TMIN_lag5': [],

            'TMAX_lag6': [],
            'TMIN_lag6': [],

            'FOURIER_SIN': [],
            'FOURIER_COS': [],

            'FOURIER_SIN_lag1': [],
            'FOURIER_COS_lag1': [],

            'FOURIER_SIN_lag2': [],
            'FOURIER_COS_lag2': [],

            'FOURIER_SIN_lag3': [],
            'FOURIER_COS_lag3': [],

            'FOURIER_SIN_lag4': [],
            'FOURIER_COS_lag4': [],

            'FOURIER_SIN_lag5': [],
            'FOURIER_COS_lag5': [],

            'FOURIER_SIN_lag6': [],
            'FOURIER_COS_lag6': [],
        }      

        # Preprocess Rows
        list_of_ids = []
        for noaa_row in input_rows:
            list_of_ids.append(noaa_row.input_id)
            
            input_data['TMAX_lag1'].append((noaa_row.tmax_lag1 - self.MEAN_TEMP["TMAX"])/self.STD_TEMP["TMAX"])
            input_data['TMIN_lag1'].append((noaa_row.tmin_lag1 - self.MEAN_TEMP["TMIN"])/self.STD_TEMP["TMIN"])
            
            input_data['TMAX_lag2'].append((noaa_row.tmax_lag2 - self.MEAN_TEMP["TMAX"])/self.STD_TEMP["TMAX"])
            input_data['TMIN_lag2'].append((noaa_row.tmin_lag2 - self.MEAN_TEMP["TMIN"])/self.STD_TEMP["TMIN"])
            
            input_data['TMAX_lag3'].append((noaa_row.tmax_lag3 - self.MEAN_TEMP["TMAX"])/self.STD_TEMP["TMAX"])
            input_data['TMIN_lag3'].append((noaa_row.tmin_lag3 - self.MEAN_TEMP["TMIN"])/self.STD_TEMP["TMIN"])
            
            input_data['TMAX_lag4'].append((noaa_row.tmax_lag4 - self.MEAN_TEMP["TMAX"])/self.STD_TEMP["TMAX"])
            input_data['TMIN_lag4'].append((noaa_row.tmin_lag4 - self.MEAN_TEMP["TMIN"])/self.STD_TEMP["TMIN"])
            
            input_data['TMAX_lag5'].append((noaa_row.tmax_lag5 - self.MEAN_TEMP["TMAX"])/self.STD_TEMP["TMAX"])
            input_data['TMIN_lag5'].append((noaa_row.tmin_lag5 - self.MEAN_TEMP["TMIN"])/self.STD_TEMP["TMIN"])
            
            input_data['TMAX_lag6'].append((noaa_row.tmax_lag6 - self.MEAN_TEMP["TMAX"])/self.STD_TEMP["TMAX"])
            input_data['TMIN_lag6'].append((noaa_row.tmin_lag6 - self.MEAN_TEMP["TMIN"])/self.STD_TEMP["TMIN"])

            input_data['FOURIER_SIN'].append(fourier_sin(noaa_row.date_est))
            input_data['FOURIER_COS'].append(fourier_cos(noaa_row.date_est))
            
            input_data['FOURIER_SIN_lag1'].append(fourier_sin(noaa_row.date_est_lag1))
            input_data['FOURIER_COS_lag1'].append(fourier_cos(noaa_row.date_est_lag1))

            input_data['FOURIER_SIN_lag2'].append(fourier_sin(noaa_row.date_est_lag2))
            input_data['FOURIER_COS_lag2'].append(fourier_cos(noaa_row.date_est_lag2))

            input_data['FOURIER_SIN_lag3'].append(fourier_sin(noaa_row.date_est_lag3))
            input_data['FOURIER_COS_lag3'].append(fourier_cos(noaa_row.date_est_lag3))

            input_data['FOURIER_SIN_lag4'].append(fourier_sin(noaa_row.date_est_lag4))
            input_data['FOURIER_COS_lag4'].append(fourier_cos(noaa_row.date_est_lag4))

            input_data['FOURIER_SIN_lag5'].append(fourier_sin(noaa_row.date_est_lag5))
            input_data['FOURIER_COS_lag5'].append(fourier_cos(noaa_row.date_est_lag5))

            input_data['FOURIER_SIN_lag6'].append(fourier_sin(noaa_row.date_est_lag6))
            input_data['FOURIER_COS_lag6'].append(fourier_cos(noaa_row.date_est_lag6))

        # Run Models
        input_df = pd.DataFrame(input_data)
        X_features = input_df[self.model_data['features']].values
        linear_model = self.model_data['model']
        model_outputs = linear_model.predict(X_features)

        # Organize Outputs
        output = []
        for index in range(len(list_of_ids)):
            output.append(ModelPredictions(
                model_type=self.model_name,
                input_id=list_of_ids[index],
                pred_tmax=(model_outputs[index][0]*self.STD_TEMP['TMAX'] + self.MEAN_TEMP['TMAX']).item(),
                pred_tmin=(model_outputs[index][1]*self.STD_TEMP['TMIN'] + self.MEAN_TEMP['TMIN']).item()
            ))

        return output

# XGBoost
class XGBoostModel(BaseModel):
    def __init__(self, model_url, MEAN_TEMP, STD_TEMP):
        self.model_name = ModelTypes.XGBOOST
        self.model = xgb.XGBRegressor(n_jobs=-1)
        self.model.load_model(model_url)
        self.MEAN_TEMP = MEAN_TEMP
        self.STD_TEMP = STD_TEMP
    
    def forecast(self, input_rows: list[NOAAInputs]) -> list[ModelPredictions]:
        input_data = {
            'TMAX_lag1': [],
            'TMIN_lag1': [],
            
            'TMAX_lag2': [],
            'TMIN_lag2': [],

            'TMAX_lag3': [],
            'TMIN_lag3': [],

            'TMAX_lag4': [],
            'TMIN_lag4': [],
            
            'TMAX_lag5': [],
            'TMIN_lag5': [],

            'TMAX_lag6': [],
            'TMIN_lag6': [],

            'DATE_OF_YEAR': [],

            'FOURIER_SIN': [],
            'FOURIER_COS': [],

            'FOURIER_SIN_lag1': [],
            'FOURIER_COS_lag1': [],

            'FOURIER_SIN_lag2': [],
            'FOURIER_COS_lag2': [],

            'FOURIER_SIN_lag3': [],
            'FOURIER_COS_lag3': [],

            'FOURIER_SIN_lag4': [],
            'FOURIER_COS_lag4': [],

            'FOURIER_SIN_lag5': [],
            'FOURIER_COS_lag5': [],

            'FOURIER_SIN_lag6': [],
            'FOURIER_COS_lag6': [],
        }      

        # Preprocess Rows
        list_of_ids = []
        for noaa_row in input_rows:
            list_of_ids.append(noaa_row.input_id)
            
            input_data['TMAX_lag1'].append((noaa_row.tmax_lag1 - self.MEAN_TEMP["TMAX"])/self.STD_TEMP["TMAX"])
            input_data['TMIN_lag1'].append((noaa_row.tmin_lag1 - self.MEAN_TEMP["TMIN"])/self.STD_TEMP["TMIN"])
            
            input_data['TMAX_lag2'].append((noaa_row.tmax_lag2 - self.MEAN_TEMP["TMAX"])/self.STD_TEMP["TMAX"])
            input_data['TMIN_lag2'].append((noaa_row.tmin_lag2 - self.MEAN_TEMP["TMIN"])/self.STD_TEMP["TMIN"])
            
            input_data['TMAX_lag3'].append((noaa_row.tmax_lag3 - self.MEAN_TEMP["TMAX"])/self.STD_TEMP["TMAX"])
            input_data['TMIN_lag3'].append((noaa_row.tmin_lag3 - self.MEAN_TEMP["TMIN"])/self.STD_TEMP["TMIN"])
            
            input_data['TMAX_lag4'].append((noaa_row.tmax_lag4 - self.MEAN_TEMP["TMAX"])/self.STD_TEMP["TMAX"])
            input_data['TMIN_lag4'].append((noaa_row.tmin_lag4 - self.MEAN_TEMP["TMIN"])/self.STD_TEMP["TMIN"])
            
            input_data['TMAX_lag5'].append((noaa_row.tmax_lag5 - self.MEAN_TEMP["TMAX"])/self.STD_TEMP["TMAX"])
            input_data['TMIN_lag5'].append((noaa_row.tmin_lag5 - self.MEAN_TEMP["TMIN"])/self.STD_TEMP["TMIN"])
            
            input_data['TMAX_lag6'].append((noaa_row.tmax_lag6 - self.MEAN_TEMP["TMAX"])/self.STD_TEMP["TMAX"])
            input_data['TMIN_lag6'].append((noaa_row.tmin_lag6 - self.MEAN_TEMP["TMIN"])/self.STD_TEMP["TMIN"])

            input_data['DATE_OF_YEAR'].append(int(noaa_row.date_est.strftime('%j')))

            input_data['FOURIER_SIN'].append(fourier_sin(noaa_row.date_est))
            input_data['FOURIER_COS'].append(fourier_cos(noaa_row.date_est))
            
            input_data['FOURIER_SIN_lag1'].append(fourier_sin(noaa_row.date_est_lag1))
            input_data['FOURIER_COS_lag1'].append(fourier_cos(noaa_row.date_est_lag1))

            input_data['FOURIER_SIN_lag2'].append(fourier_sin(noaa_row.date_est_lag2))
            input_data['FOURIER_COS_lag2'].append(fourier_cos(noaa_row.date_est_lag2))

            input_data['FOURIER_SIN_lag3'].append(fourier_sin(noaa_row.date_est_lag3))
            input_data['FOURIER_COS_lag3'].append(fourier_cos(noaa_row.date_est_lag3))

            input_data['FOURIER_SIN_lag4'].append(fourier_sin(noaa_row.date_est_lag4))
            input_data['FOURIER_COS_lag4'].append(fourier_cos(noaa_row.date_est_lag4))

            input_data['FOURIER_SIN_lag5'].append(fourier_sin(noaa_row.date_est_lag5))
            input_data['FOURIER_COS_lag5'].append(fourier_cos(noaa_row.date_est_lag5))

            input_data['FOURIER_SIN_lag6'].append(fourier_sin(noaa_row.date_est_lag6))
            input_data['FOURIER_COS_lag6'].append(fourier_cos(noaa_row.date_est_lag6))

        # Run Model Predictions
        input_df = pd.DataFrame(input_data)
        X_features = input_df[self.model.feature_names_in_]
        model_outputs = self.model.predict(X_features)

        # Organize Outputs
        output = []
        for index in range(len(list_of_ids)):
            output.append(ModelPredictions(
                model_type=self.model_name,
                input_id=list_of_ids[index],
                pred_tmax=(model_outputs[index][0]*self.STD_TEMP['TMAX'] + self.MEAN_TEMP['TMAX']).item(),
                pred_tmin=(model_outputs[index][1]*self.STD_TEMP['TMIN'] + self.MEAN_TEMP['TMIN']).item()
            ))

        return output

# LSTM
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

class LSTMModel(BaseModel):
    def __init__(self, model_url, MEAN_TEMP, STD_TEMP):
        self.model_name = ModelTypes.LSTM
        self.state_dict = torch.load(model_url)
        self.device = torch.device(torch.accelerator.current_accelerator() if torch.accelerator.is_available() else "cpu")
        self.model = WeatherRNN(RNN_HIDDEN=128, NN_HIDDEN=32)
        self.model.load_state_dict(self.state_dict)
        self.model = self.model.to(self.device)
        self.model.eval()
        self.MEAN_TEMP = MEAN_TEMP
        self.STD_TEMP = STD_TEMP

    @torch.no_grad()
    def forecast(self, input_rows:list[NOAAInputs]) -> list[ModelPredictions]:
        # Preprocess Input Rows
        lag_features = []
        current_feature = []
        list_of_ids = []

        for noaa_input in input_rows:
            list_of_ids.append(noaa_input.input_id)
            input_data = {
                'TMAX_lag1': ((noaa_input.tmax_lag1 - self.MEAN_TEMP['TMAX'])/self.STD_TEMP['TMAX']),
                'TMIN_lag1': ((noaa_input.tmin_lag1 - self.MEAN_TEMP['TMIN'])/self.STD_TEMP['TMIN']),
                
                'TMAX_lag2': ((noaa_input.tmax_lag2 - self.MEAN_TEMP['TMAX'])/self.STD_TEMP['TMAX']),
                'TMIN_lag2': ((noaa_input.tmin_lag2 - self.MEAN_TEMP['TMIN'])/self.STD_TEMP['TMIN']),
    
                'TMAX_lag3': ((noaa_input.tmax_lag3 - self.MEAN_TEMP['TMAX'])/self.STD_TEMP['TMAX']),
                'TMIN_lag3': ((noaa_input.tmin_lag3 - self.MEAN_TEMP['TMIN'])/self.STD_TEMP['TMIN']),
    
                'TMAX_lag4': ((noaa_input.tmax_lag4 - self.MEAN_TEMP['TMAX'])/self.STD_TEMP['TMAX']),
                'TMIN_lag4': ((noaa_input.tmin_lag4 - self.MEAN_TEMP['TMIN'])/self.STD_TEMP['TMIN']),
    
                'TMAX_lag5': ((noaa_input.tmax_lag5 - self.MEAN_TEMP['TMAX'])/self.STD_TEMP['TMAX']),
                'TMIN_lag5': ((noaa_input.tmin_lag5 - self.MEAN_TEMP['TMIN'])/self.STD_TEMP['TMIN']),
    
                'TMAX_lag6': ((noaa_input.tmax_lag6 - self.MEAN_TEMP['TMAX'])/self.STD_TEMP['TMAX']),
                'TMIN_lag6': ((noaa_input.tmin_lag6 - self.MEAN_TEMP['TMIN'])/self.STD_TEMP['TMIN']),
    
                'FOURIER_SIN': fourier_sin(noaa_input.date_est),
                'FOURIER_COS': fourier_cos(noaa_input.date_est),
    
                'FOURIER_SIN_lag1': fourier_sin(noaa_input.date_est_lag1),
                'FOURIER_COS_lag1': fourier_cos(noaa_input.date_est_lag1),
    
                'FOURIER_SIN_lag2': fourier_sin(noaa_input.date_est_lag2),
                'FOURIER_COS_lag2': fourier_cos(noaa_input.date_est_lag2),
    
                'FOURIER_SIN_lag3': fourier_sin(noaa_input.date_est_lag3),
                'FOURIER_COS_lag3': fourier_cos(noaa_input.date_est_lag3),
    
                'FOURIER_SIN_lag4': fourier_sin(noaa_input.date_est_lag4),
                'FOURIER_COS_lag4': fourier_cos(noaa_input.date_est_lag4),
    
                'FOURIER_SIN_lag5': fourier_sin(noaa_input.date_est_lag5),
                'FOURIER_COS_lag5': fourier_cos(noaa_input.date_est_lag5),
    
                'FOURIER_SIN_lag6': fourier_sin(noaa_input.date_est_lag6),
                'FOURIER_COS_lag6': fourier_cos(noaa_input.date_est_lag6),
            }
            
            lag_features.append([
                [input_data['TMAX_lag6'], input_data["TMIN_lag6"], input_data["FOURIER_SIN_lag6"], input_data["FOURIER_COS_lag6"]],
                [input_data['TMAX_lag5'], input_data["TMIN_lag5"], input_data["FOURIER_SIN_lag5"], input_data["FOURIER_COS_lag5"]],
                [input_data['TMAX_lag4'], input_data["TMIN_lag4"], input_data["FOURIER_SIN_lag4"], input_data["FOURIER_COS_lag4"]],
                [input_data['TMAX_lag3'], input_data["TMIN_lag3"], input_data["FOURIER_SIN_lag3"], input_data["FOURIER_COS_lag3"]],
                [input_data['TMAX_lag2'], input_data["TMIN_lag2"], input_data["FOURIER_SIN_lag2"], input_data["FOURIER_COS_lag2"]],
                [input_data['TMAX_lag1'], input_data["TMIN_lag1"], input_data["FOURIER_SIN_lag1"], input_data["FOURIER_COS_lag1"]],
            ])

            current_feature.append([
                input_data['FOURIER_SIN'], input_data['FOURIER_COS']
            ])

        input_tensordict = TensorDict(
            {
                "lag_features": torch.Tensor(np.array(lag_features)),
                "fourier": torch.Tensor(np.array(current_feature)),
            }
        )

        model_outputs = self.model(input_tensordict)

        # Organize Outputs
        output = []
        for index in range(len(list_of_ids)):
            output.append(ModelPredictions(
                model_type=self.model_name,
                input_id=list_of_ids[index],
                pred_tmax=(model_outputs[index][0]*self.STD_TEMP['TMAX'] + self.MEAN_TEMP['TMAX']).item(),
                pred_tmin=(model_outputs[index][1]*self.STD_TEMP['TMIN'] + self.MEAN_TEMP['TMIN']).item()
            ))
        
        return output

if __name__ == "__main__":
    with open(r'./artifacts/metadata.json', 'r') as fp:
        data = json.load(fp)
        MEAN_TEMP = data['MEAN_TEMP']
        STD_TEMP = data['STD_TEMP']

    noaa_inputs = [
        NOAAInputs(
            input_id=9999,
            date_est=date(year=2026, month=12, day=8),

            date_est_lag1=date(year=2026, month=12, day=7),
            tmax_lag1=80.96,
            tmin_lag1=71.60,
            day_count_lag1=58,
            night_count_lag1=49,
            
            date_est_lag2=date(year=2026, month=12, day=6),
            tmax_lag2=82.40,
            tmin_lag2=73.04,
            day_count_lag2=65,
            night_count_lag2=39,

            date_est_lag3=date(year=2026, month=12, day=5),
            tmax_lag3=84.20,
            tmin_lag3=73.40,
            day_count_lag3=69,
            night_count_lag3=57,

            date_est_lag4=date(year=2026, month=12, day=4),
            tmax_lag4=86.00,
            tmin_lag4=75.02,
            day_count_lag4=81,
            night_count_lag4=49,
            
            date_est_lag5=date(year=2026, month=12, day=3),
            tmax_lag5=84.20,
            tmin_lag5=69.08,
            day_count_lag5=83,
            night_count_lag5=59,

            date_est_lag6=date(year=2026, month=12, day=2),
            tmax_lag6=80.60,
            tmin_lag6=66.02,
            day_count_lag6=66,
            night_count_lag6=63,
        )
    ]

    print("Original Input:")
    print(noaa_inputs)
    print(f"True 2026-12-08 TMAX/TMIN: {80.96}/{69.8}")

    print("\nBase Model Predictions:")
    start_time = datetime.now()
    base_model = BaseModel()
    end_time = datetime.now()
    print(base_model.forecast(noaa_inputs))
    print(f"Time Length: {(end_time - start_time).total_seconds()}s")

    print("\nPersistance Baseline Predictions:")
    start_time = datetime.now()
    persistence_model = PersistenceModel()
    print(persistence_model.forecast(noaa_inputs))
    end_time = datetime.now()
    print(f"Time Length: {(end_time - start_time).total_seconds()}s")

    print("\nClimatological Baseline Predictions:")
    start_time = datetime.now()
    climatological_model = ClimatologicalModel(r'./artifacts/climatological/climatological_model.csv')
    print(climatological_model.forecast(noaa_inputs))
    end_time = datetime.now()
    print(f"Time Length: {(end_time - start_time).total_seconds()}s")

    print("\nLinear Model Predictions:")
    start_time = datetime.now()
    linear_model = LinearModel(r'./artifacts/linear/linear_model.joblib', MEAN_TEMP=MEAN_TEMP, STD_TEMP=STD_TEMP)
    print(linear_model.forecast(noaa_inputs))
    end_time = datetime.now()
    print(f"Time Length: {(end_time - start_time).total_seconds()}s")

    print("\nXGBoost Model Predictions:")
    start_time = datetime.now()
    xgboost_model = XGBoostModel(r'./artifacts/xgboost/xgbregressor_model.json', MEAN_TEMP=MEAN_TEMP, STD_TEMP=STD_TEMP)
    print(xgboost_model.forecast(noaa_inputs))
    end_time = datetime.now()
    print(f"Time Length: {(end_time - start_time).total_seconds()}s")

    print("\nLSTM Model Predictions:")
    start_time = datetime.now()
    lstm_model = LSTMModel(r'./artifacts/lstm/lstm_model.pt', MEAN_TEMP=MEAN_TEMP, STD_TEMP=STD_TEMP)
    print(lstm_model.forecast(noaa_inputs))
    end_time = datetime.now()
    print(f"Time Length: {(end_time - start_time).total_seconds()}s")
