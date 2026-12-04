"""
noaa_inputs
- *input_id	[int]
- date		[date] UNIQUE
- log_timestamp [datetime]
- tmax_lag1	[float]
- tmin_lag1	[float]
- dp_num_lag1	[int] # used to count the number of datapoints used during tmin/tmax calculation
- flags_lag1	[IDK a good type]
.....
- tmax_lag6 [float]
- tmin_lag6 [float]
- dp_num_lag6 [int]
- flags_lag6 [IDK a good type]

actual_weather
- *actual_id	[int]
- date		[date] UNIQUE
- log_timestamp [datetime]
- tmax		[float]
- tmin		[float]

model_predictions
- *pred_id [int]
- input_id [int] FOREIGN to noaa_inputs
- log_timestamp [datetime]
- model_type [string]
- pred_tmax [float]
- pred_tmin [float]
"""

from typing import List
from typing import Optional
from sqlalchemy import Date, DateTime, ForeignKey, Enum as SQLEnum, UniqueConstraint
from sqlalchemy.orm import DeclarativeBase
from sqlalchemy.orm import Mapped
from sqlalchemy import create_engine
from sqlalchemy import func
from sqlalchemy.orm import mapped_column
from sqlalchemy.orm import relationship

from datetime import date, datetime
from dotenv import load_dotenv
from enum import Enum
import os

class Base(DeclarativeBase):
    pass

# Main Input Database
class NOAA_Inputs(Base):
    __tablename__ = "noaa_inputs"

    input_id:Mapped[int] = mapped_column(primary_key=True)
    date:Mapped[date] = mapped_column(Date(), unique=True)
    log_timestamp:Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.timezone("UTC", func.now()))

    tmax_lag1:Mapped[float]
    tmin_lag1:Mapped[float]
    dp_num_lag1:Mapped[int]
    flags_lag1:Mapped[str]
    
    tmax_lag2:Mapped[float]
    tmin_lag2:Mapped[float]
    dp_num_lag2:Mapped[int]
    flags_lag2:Mapped[str]
    
    tmax_lag3:Mapped[float]
    tmin_lag3:Mapped[float]
    dp_num_lag3:Mapped[int]
    flags_lag3:Mapped[str]
    
    tmax_lag4:Mapped[float]
    tmin_lag4:Mapped[float]
    dp_num_lag4:Mapped[int]
    flags_lag4:Mapped[str]
    
    tmax_lag5:Mapped[float]
    tmin_lag5:Mapped[float]
    dp_num_lag5:Mapped[int]
    flags_lag5:Mapped[str]
    
    tmax_lag6:Mapped[float]
    tmin_lag6:Mapped[float]
    dp_num_lag6:Mapped[int]
    flags_lag6:Mapped[str]

    model_predictions:Mapped[List["Model_Predictions"]] = relationship(back_populates="input_data", cascade="all, delete-orphan", passive_deletes=True)

    def __repr__(self):
        return (
            f"NOAA_Inputs(input_id={self.input_id}, date={self.date}, log_timestamp={self.log_timestamp}"
            f" tmax_lag1={self.tmax_lag1}, tmin_lag1={self.tmin_lag1}, dp_num_lag1={self.dp_num_lag1}, flags_lag1={self.flags_lag1}"
            f" tmax_lag2={self.tmax_lag2}, tmin_lag2={self.tmin_lag2}, dp_num_lag2={self.dp_num_lag2}, flags_lag2={self.flags_lag2}"
            f" tmax_lag3={self.tmax_lag3}, tmin_lag3={self.tmin_lag3}, dp_num_lag3={self.dp_num_lag3}, flags_lag3={self.flags_lag3}"
            f" tmax_lag4={self.tmax_lag4}, tmin_lag4={self.tmin_lag4}, dp_num_lag4={self.dp_num_lag4}, flags_lag4={self.flags_lag4}"
            f" tmax_lag5={self.tmax_lag5}, tmin_lag5={self.tmin_lag5}, dp_num_lag5={self.dp_num_lag5}, flags_lag5={self.flags_lag5}"
            f" tmax_lag6={self.tmax_lag6}, tmin_lag6={self.tmin_lag6}, dp_num_lag6={self.dp_num_lag6}, flags_lag6={self.flags_lag6})"
        )

# True Data
class Actual_Weather(Base):
    __tablename__ = "actual_weather"

    actual_weather_id:Mapped[int] = mapped_column(primary_key=True)
    date:Mapped[date] = mapped_column(Date(), unique=True)
    log_timestamp:Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.timezone("UTC", func.now()))
    tmax:Mapped[float]
    tmin:Mapped[float]

    def __repr__(self):
        return (
            f"Actual_Weather(actual_weather={self.actual_weather_id}, date={self.date}, log_timestamp={self.log_timestamp}, tmax={self.tmax}, tmin={self.tmin})"
        )

# Model Prediction Databases
class Model_Types(Enum):
    PERSISTENCE = "persistence"
    CLIMATOLOGICAL = "climatological"
    LINEAR = "linear"
    XGBOOST = "xgboost"
    LSTM = "lstm"

class Model_Predictions(Base):
    __tablename__ = "model_predictions"
    __table_args__ = (
        UniqueConstraint(
            "input_id",
            "model_type",
            name="unique_input_model_pair"
        ),
    )

    prediction_id:Mapped[int] = mapped_column(primary_key=True)
    model_type:Mapped[Model_Types] = mapped_column(
        SQLEnum(Model_Types, values_callable=lambda obj: [e.value for e in obj])
    )
    input_id:Mapped[int] = mapped_column(ForeignKey("noaa_inputs.input_id", ondelete="CASCADE"))
    log_timestamp:Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.timezone("UTC", func.now()))
    pred_tmax:Mapped[float]
    pred_tmin:Mapped[float]

    input_data:Mapped["NOAA_Inputs"] = relationship(back_populates="model_predictions")

    def __repr__(self):
        return (
            f"Model_Predictions(prediction_id={self.prediction_id}, input_id={self.input_id}, log_timestamp={self.log_timestamp}, model_type={self.model_type}, pred_tmax={self.pred_tmax}, pred_tmin={self.pred_tmin})"
        )
    
# Testing out SQLAlchemy with this dummy table
# class LinearTable(Base):
#     __tablename__ = "linear_table"
#     input_id:Mapped[int] = mapped_column(primary_key=True)
#     x:Mapped[float]
#     y:Mapped[float]

#     def __repr__(self):
#         return f"LinearTable(input_id={self.input_id}, x={self.x}, y={self.y})"