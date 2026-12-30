from ..db.database_models import ModelTypes

from pydantic import BaseModel
from pydantic.config import ConfigDict

import datetime
import typing

# General Schema
class AvailableDatesOut(BaseModel):
    all_dates: list[datetime.date]
    
    model_config = ConfigDict(
        json_schema_extra={
            "examples": [
                {
                  "all_dates": [
                    "2026-12-10",
                    "2026-12-11",
                    "2026-12-12",
                    "2026-12-13",
                    "2026-12-14",
                    "2026-12-15",
                    "2026-12-16",
                    "2026-12-17",
                    "2026-12-18",
                    "2026-12-19",
                    "2026-12-20",
                    "2026-12-21",
                    "2026-12-22",
                    "2026-12-23",
                    "2026-12-24",
                    "2026-12-25",
                    "2026-12-26",
                    "2026-12-27",
                    "2026-12-28"
                  ]
                }
            ]
        }
    )

# Predicted Weather Schema
class ModelPredictionCard(BaseModel):
    log_timestamp_utc: datetime.datetime | None
    pred_tmax: float | None
    pred_tmin: float | None

class AllModelPredictionsOut(BaseModel):
    date: datetime.date
    model_predictions: dict[ModelTypes, ModelPredictionCard]

    model_config = ConfigDict(
        json_schema_extra={
            "examples": [
                {
                  "date": "2026-12-25",
                  "model_predictions": {
                    "persistence": {
                      "log_timestamp_utc": "2026-12-25T17:25:37.824629Z",
                      "pred_tmax": 78.8,
                      "pred_tmin": 51.8
                    },
                    "climatological": {
                      "log_timestamp_utc": "2026-12-25T17:25:38.142593Z",
                      "pred_tmax": 71.1086956521739,
                      "pred_tmin": 53.52173913043478
                    },
                    "linear": {
                      "log_timestamp_utc": "2026-12-25T17:25:38.556596Z",
                      "pred_tmax": 74.25586917901362,
                      "pred_tmin": 52.43615574804243
                    },
                    "xgboost": {
                      "log_timestamp_utc": "2026-12-25T17:25:38.880644Z",
                      "pred_tmax": 70.91802215576172,
                      "pred_tmin": 50.04025650024414
                    },
                    "lstm": {
                      "log_timestamp_utc": "2026-12-25T17:25:39.199775Z",
                      "pred_tmax": 69.66072082519531,
                      "pred_tmin": 48.17076110839844
                    }
                  }
                },
                {
                  "date": "2026-12-24",
                  "model_predictions": {
                    "persistence": {
                      "log_timestamp_utc": "2026-12-24T17:29:10.619564Z",
                      "pred_tmax": 80.96,
                      "pred_tmin": 69.08
                    },
                    "climatological": {
                      "log_timestamp_utc": "2026-12-24T17:29:10.949886Z",
                      "pred_tmax": 72.23913043478261,
                      "pred_tmin": 54.06521739130435
                    },
                    "linear": {
                      "log_timestamp_utc": "2026-12-24T17:29:11.363613Z",
                      "pred_tmax": 77.04753740882191,
                      "pred_tmin": 65.04651578087532
                    },
                    "xgboost": {
                      "log_timestamp_utc": "2026-12-24T17:29:11.705616Z",
                      "pred_tmax": 77.19282531738281,
                      "pred_tmin": 63.710975646972656
                    },
                    "lstm": {
                      "log_timestamp_utc": "2026-12-24T17:29:12.036903Z",
                      "pred_tmax": 78.0478286743164,
                      "pred_tmin": 65.20462036132812
                    }
                  }
                },
                {
                  "date": "2026-12-24",
                  "model_predictions": {
                    "persistence": {
                      "log_timestamp_utc": "2026-12-24T17:29:10.619564Z",
                      "pred_tmax": 80.96,
                      "pred_tmin": 69.08
                    },
                    "climatological": {
                      "log_timestamp_utc": "2026-12-24T17:29:10.949886Z",
                      "pred_tmax": 72.23913043478261,
                      "pred_tmin": 54.06521739130435
                    },
                    "linear": {
                      "log_timestamp_utc": "2026-12-24T17:29:11.363613Z",
                      "pred_tmax": 77.04753740882191,
                      "pred_tmin": 65.04651578087532
                    },
                    "xgboost": {
                      "log_timestamp_utc": "2026-12-24T17:29:11.705616Z",
                      "pred_tmax": 77.19282531738281,
                      "pred_tmin": 63.710975646972656
                    },
                    "lstm": {
                      "log_timestamp_utc": "2026-12-24T17:29:12.036903Z",
                      "pred_tmax": 78.0478286743164,
                      "pred_tmin": 65.20462036132812
                    }
                  }
                }
            ]
        }
    )

# True Weather Schema
class TrueWeatherOut(BaseModel):
    date: datetime.date
    log_timestamp_utc: datetime.datetime
    tmax: float
    tmin: float

    model_config = ConfigDict(
        json_schema_extra={
            "examples": [
                {
                  "date": "2026-12-27",
                  "log_timestamp_utc": "2026-12-28T21:12:50.680822Z",
                  "tmax": 73.4,
                  "tmin": 55.04
                },
                {
                  "date": "2026-12-26",
                  "log_timestamp_utc": "2026-12-27T17:09:18.192029Z",
                  "tmax": 66.92,
                  "tmin": 41
                }
            ]
        }
    )

# Model Inputs Schema
class ModelLagFeature(BaseModel):
    date: datetime.date
    tmax: float
    tmin: float
    day_count: int
    night_count: int

class ModelInputsOut(BaseModel):
    date: datetime.date
    log_timestamp_utc: datetime.datetime
    lag1: ModelLagFeature
    lag2: ModelLagFeature
    lag3: ModelLagFeature
    lag4: ModelLagFeature
    lag5: ModelLagFeature
    lag6: ModelLagFeature

    model_config = ConfigDict(
        json_schema_extra={
            "examples": [
                {
                  "date": "2026-12-28",
                  "log_timestamp_utc": "2026-12-28T21:12:50.328603Z",
                  "lag1": {
                    "date": "2026-12-27",
                    "tmax": 73.4,
                    "tmin": 55.04,
                    "day_count": 55,
                    "night_count": 62
                  },
                  "lag2": {
                    "date": "2026-12-26",
                    "tmax": 66.92,
                    "tmin": 41,
                    "day_count": 75,
                    "night_count": 37
                  },
                  "lag3": {
                    "date": "2026-12-25",
                    "tmax": 53.6,
                    "tmin": 42.08,
                    "day_count": 59,
                    "night_count": 34
                  },
                  "lag4": {
                    "date": "2026-12-24",
                    "tmax": 78.8,
                    "tmin": 51.8,
                    "day_count": 84,
                    "night_count": 59
                  },
                  "lag5": {
                    "date": "2026-12-23",
                    "tmax": 80.96,
                    "tmin": 69.08,
                    "day_count": 67,
                    "night_count": 64
                  },
                  "lag6": {
                    "date": "2026-12-22",
                    "tmax": 80.6,
                    "tmin": 64.04,
                    "day_count": 76,
                    "night_count": 55
                  }
                }
            ]
        }
    )