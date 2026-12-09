import numpy as np
import pandas as pd
from matplotlib import pyplot as plt

from ..db.database_models import ModelTypes

import xgboost as xgb

from datetime import date, timedelta, timezone
import math
import joblib
import json
from zoneinfo import ZoneInfo

with open(r'./artifacts/metadata.json', 'r') as fp:
    data = json.load(fp)
    MEAN_TEMP = data['MEAN_TEMP']
    STD_TEMP = data['STD_TEMP']

# Fourier Feature Classes
def fourier_sin(date_feature: date):
    return math.sin(2*math.pi*(int(date_feature.strftime('%j')) - 1)/365)

def fourier_cos(date_feature: date):
    return math.cos(2*math.pi*(int(date_feature.strftime('%j')) - 1)/365)

# Parent Class
class BaseModel():
    def __init__(self):
        pass

    def forecast(self, api_df: pd.DataFrame):
        return {"pred_TMAX": 9999, "pred_TMIN": -9999}

# Persistence
class PersistenceModel(BaseModel):
    def __init__(self):
        self.model_name = ModelTypes.PERSISTENCE
    def forecast(self, api_df: pd.DataFrame):
        date_lag_dates = api_df.columns.sort_values(ascending=False)
        date_lag1 = date_lag_dates[0]
        return {"pred_TMAX": api_df.loc['TMAX', date_lag1].item(), "pred_TMIN": api_df.loc['TMIN', date_lag1].item()}

# Climatological
class ClimatologicalModel(BaseModel):
    def __init__(self, model_url):
        self.model_name = ModelTypes.CLIMATOLOGICAL
        self.climatological_csv = pd.read_csv(model_url).set_index("DATE_OF_YEAR")
    
    def forecast(self, api_df: pd.DataFrame):
        date_lag_dates = api_df.columns.sort_values(ascending=False)
        date_lag1 = date_lag_dates[0]
        curr_date = date_lag1 + timedelta(days=1)
        day_of_the_year = int(curr_date.strftime('%j'))
        return {"pred_TMAX": self.climatological_csv.loc[day_of_the_year, 'TMAX'].item(), "pred_TMIN": self.climatological_csv.loc[day_of_the_year, 'TMIN'].item()}

# Linear
class LinearModel(BaseModel):
    def __init__(self):
        self.model_name = ModelTypes.LINEAR
        self.model_data = joblib.load(r'./artifacts/linear/linear_model.joblib')
    
    def forecast(self, api_df: pd.DataFrame):
        date_lag_dates = api_df.columns.sort_values(ascending=False)
        date_lag1, date_lag2, date_lag3, date_lag4, date_lag5, date_lag6 = date_lag_dates
        curr_date = date_lag1 + timedelta(days=1)

        input_data = {
            'TMAX_lag1': [(api_df.loc['TMAX', date_lag1] - MEAN_TEMP['TMAX'])/STD_TEMP['TMAX']],
            'TMIN_lag1': [(api_df.loc['TMIN', date_lag1] - MEAN_TEMP['TMIN'])/STD_TEMP['TMIN']],
            
            'TMAX_lag2': [(api_df.loc['TMAX', date_lag2] - MEAN_TEMP['TMAX'])/STD_TEMP['TMAX']],
            'TMIN_lag2': [(api_df.loc['TMIN', date_lag2] - MEAN_TEMP['TMIN'])/STD_TEMP['TMIN']],

            'TMAX_lag3': [(api_df.loc['TMAX', date_lag3] - MEAN_TEMP['TMAX'])/STD_TEMP['TMAX']],
            'TMIN_lag3': [(api_df.loc['TMIN', date_lag3] - MEAN_TEMP['TMIN'])/STD_TEMP['TMIN']],

            'TMAX_lag4': [(api_df.loc['TMAX', date_lag4] - MEAN_TEMP['TMAX'])/STD_TEMP['TMAX']],
            'TMIN_lag4': [(api_df.loc['TMIN', date_lag4] - MEAN_TEMP['TMIN'])/STD_TEMP['TMIN']],

            'TMAX_lag5': [(api_df.loc['TMAX', date_lag5] - MEAN_TEMP['TMAX'])/STD_TEMP['TMAX']],
            'TMIN_lag5': [(api_df.loc['TMIN', date_lag5] - MEAN_TEMP['TMIN'])/STD_TEMP['TMIN']],

            'TMAX_lag6': [(api_df.loc['TMAX', date_lag6] - MEAN_TEMP['TMAX'])/STD_TEMP['TMAX']],
            'TMIN_lag6': [(api_df.loc['TMIN', date_lag6] - MEAN_TEMP['TMIN'])/STD_TEMP['TMIN']],

            'FOURIER_SIN': [fourier_sin(curr_date)],
            'FOURIER_COS': [fourier_cos(curr_date)],

            'FOURIER_SIN_lag1': [fourier_sin(date_lag1)],
            'FOURIER_COS_lag1': [fourier_cos(date_lag1)],

            'FOURIER_SIN_lag2': [fourier_sin(date_lag2)],
            'FOURIER_COS_lag2': [fourier_cos(date_lag2)],

            'FOURIER_SIN_lag3': [fourier_sin(date_lag3)],
            'FOURIER_COS_lag3': [fourier_cos(date_lag3)],

            'FOURIER_SIN_lag4': [fourier_sin(date_lag4)],
            'FOURIER_COS_lag4': [fourier_cos(date_lag4)],

            'FOURIER_SIN_lag5': [fourier_sin(date_lag5)],
            'FOURIER_COS_lag5': [fourier_cos(date_lag5)],

            'FOURIER_SIN_lag6': [fourier_sin(date_lag6)],
            'FOURIER_COS_lag6': [fourier_cos(date_lag6)],
        }        

        input_df = pd.DataFrame(input_data)
        X_features = input_df[self.model_data['features']].values
        linear_model = self.model_data['model']
        outputs = linear_model.predict(X_features)

        pred_tmax = (outputs[0][0]*STD_TEMP['TMAX'] + MEAN_TEMP['TMAX']).item()
        pred_tmin = (outputs[0][1]*STD_TEMP['TMIN'] + MEAN_TEMP['TMIN']).item()
        
        return {"pred_TMAX": pred_tmax, "pred_TMIN": pred_tmin}

# XGBoost
class XGBoostModel(BaseModel):
    def __init__(self, model_url):
        self.model_name = ModelTypes.XGBOOST
        self.model = xgb.XGBRegressor(n_jobs=-1)
        self.model.load_model(model_url)
    
    def forecast(self, api_df):
        date_lag_dates = api_df.columns.sort_values(ascending=False)
        date_lag1, date_lag2, date_lag3, date_lag4, date_lag5, date_lag6 = date_lag_dates
        curr_date = date_lag1 + timedelta(days=1)

        input_data = {
            'TMAX_lag1': [(api_df.loc['TMAX', date_lag1] - MEAN_TEMP['TMAX'])/STD_TEMP['TMAX']],
            'TMIN_lag1': [(api_df.loc['TMIN', date_lag1] - MEAN_TEMP['TMIN'])/STD_TEMP['TMIN']],
            
            'TMAX_lag2': [(api_df.loc['TMAX', date_lag2] - MEAN_TEMP['TMAX'])/STD_TEMP['TMAX']],
            'TMIN_lag2': [(api_df.loc['TMIN', date_lag2] - MEAN_TEMP['TMIN'])/STD_TEMP['TMIN']],

            'TMAX_lag3': [(api_df.loc['TMAX', date_lag3] - MEAN_TEMP['TMAX'])/STD_TEMP['TMAX']],
            'TMIN_lag3': [(api_df.loc['TMIN', date_lag3] - MEAN_TEMP['TMIN'])/STD_TEMP['TMIN']],

            'TMAX_lag4': [(api_df.loc['TMAX', date_lag4] - MEAN_TEMP['TMAX'])/STD_TEMP['TMAX']],
            'TMIN_lag4': [(api_df.loc['TMIN', date_lag4] - MEAN_TEMP['TMIN'])/STD_TEMP['TMIN']],

            'TMAX_lag5': [(api_df.loc['TMAX', date_lag5] - MEAN_TEMP['TMAX'])/STD_TEMP['TMAX']],
            'TMIN_lag5': [(api_df.loc['TMIN', date_lag5] - MEAN_TEMP['TMIN'])/STD_TEMP['TMIN']],

            'TMAX_lag6': [(api_df.loc['TMAX', date_lag6] - MEAN_TEMP['TMAX'])/STD_TEMP['TMAX']],
            'TMIN_lag6': [(api_df.loc['TMIN', date_lag6] - MEAN_TEMP['TMIN'])/STD_TEMP['TMIN']],

            'DATE_OF_YEAR': [int(curr_date.strftime('%j'))],

            'FOURIER_SIN': [fourier_sin(curr_date)],
            'FOURIER_COS': [fourier_cos(curr_date)],

            'FOURIER_SIN_lag1': [fourier_sin(date_lag1)],
            'FOURIER_COS_lag1': [fourier_cos(date_lag1)],

            'FOURIER_SIN_lag2': [fourier_sin(date_lag2)],
            'FOURIER_COS_lag2': [fourier_cos(date_lag2)],

            'FOURIER_SIN_lag3': [fourier_sin(date_lag3)],
            'FOURIER_COS_lag3': [fourier_cos(date_lag3)],

            'FOURIER_SIN_lag4': [fourier_sin(date_lag4)],
            'FOURIER_COS_lag4': [fourier_cos(date_lag4)],

            'FOURIER_SIN_lag5': [fourier_sin(date_lag5)],
            'FOURIER_COS_lag5': [fourier_cos(date_lag5)],

            'FOURIER_SIN_lag6': [fourier_sin(date_lag6)],
            'FOURIER_COS_lag6': [fourier_cos(date_lag6)],
        }        

        input_df = pd.DataFrame(input_data)
        X_features = input_df[self.model.feature_names_in_]

        outputs = self.model.predict(X_features)
        pred_tmax = (outputs[0][0]*STD_TEMP['TMAX'] + MEAN_TEMP['TMAX']).item()
        pred_tmin = (outputs[0][1]*STD_TEMP['TMIN'] + MEAN_TEMP['TMIN']).item()

        return {"pred_TMAX": pred_tmax, "pred_TMIN": pred_tmin}

# LSTM

if __name__ == "__main__":
    test_df = pd.DataFrame(
        {
            date(year=2026, month=12, day=7): {"TMAX": 80.96, "TMIN": 71.60, "day_count": 58, "night_count": 49},
            date(year=2026, month=12, day=6): {"TMAX": 82.40, "TMIN": 73.04, "day_count": 65, "night_count": 39},
            date(year=2026, month=12, day=5): {"TMAX": 84.20, "TMIN": 73.40, "day_count": 69, "night_count": 57},
            date(year=2026, month=12, day=4): {"TMAX": 86.00, "TMIN": 75.02, "day_count": 81, "night_count": 49},
            date(year=2026, month=12, day=3): {"TMAX": 84.20, "TMIN": 69.08, "day_count": 83, "night_count": 59},
            date(year=2026, month=12, day=2): {"TMAX": 80.60, "TMIN": 66.02, "day_count": 66, "night_count": 63}
        }
    )

    print("Original DataFrame:")
    print(test_df)

    print("\nBase Model Predictions:")
    base_model = BaseModel()
    print(base_model.forecast(test_df))

    print("\nPersistance Baseline Predictions:")
    persistence_model = PersistenceModel()
    print(persistence_model.forecast(test_df))

    print("\nClimatological Baseline Predictions:")
    climatological_model = ClimatologicalModel(r'./artifacts/climatological/climatological_model.csv')
    print(climatological_model.forecast(test_df))

    print("\nLinear Model Predictions:")
    linear_model = LinearModel()
    print(linear_model.forecast(test_df))

    print("\nXGBoost Model Predictions:")
    xgboost_model = XGBoostModel(r'./artifacts/xgboost/xgbregressor_model.json')
    print(xgboost_model.forecast(test_df))

