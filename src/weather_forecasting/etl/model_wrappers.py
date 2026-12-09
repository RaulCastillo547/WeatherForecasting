import numpy as np
import pandas as pd
import joblib

from ..db.database_models import ModelTypes

from datetime import date, timedelta, timezone
from zoneinfo import ZoneInfo
import json

with open(r'./artifacts/metadata.json', 'r') as fp:
    data = json.load(fp)
    MEAN_TEMP = data['MEAN_TEMP']
    STD_TEMP = data['STD_TEMP']

# Fourier Feature Classes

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
            'TMAX_lag1': 0,
            'TMIN_lag1': 0,
            
            'TMAX_lag2': 0,
            'TMIN_lag2': 0,

            'TMAX_lag3': 0,
            'TMIN_lag3': 0,

            'TMAX_lag4': 0,
            'TMIN_lag4': 0,

            'TMAX_lag5': 0,
            'TMIN_lag5': 0,

            'TMAX_lag6': 0,
            'TMIN_lag6': 0,

            'FOURIER_SIN': 0,
            'FOURIER_COS': 0,

            'FOURIER_SIN_lag1': 0,
            'FOURIER_COS_lag1': 0,

            'FOURIER_SIN_lag2': 0,
            'FOURIER_COS_lag2': 0,

            'FOURIER_SIN_lag3': 0,
            'FOURIER_COS_lag3': 0,

            'FOURIER_SIN_lag4': 0,
            'FOURIER_COS_lag4': 0,

            'FOURIER_SIN_lag5': 0,
            'FOURIER_COS_lag5': 0,

            'FOURIER_SIN_lag6': 0,
            'FOURIER_COS_lag6': 0,
        }        
        
        linear_model = self.model_data['model']
        feature_order = self.model_data['features']
        
        return {"pred_TMAX": 0, "pred_TMIN": 0}

# XGBoost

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
    print(linear_model.model_data)

