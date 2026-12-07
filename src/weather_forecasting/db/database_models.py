from typing import List
from typing import Optional
from sqlalchemy import Date, DateTime, ForeignKey, Enum as SQLEnum, UniqueConstraint
from sqlalchemy.orm import DeclarativeBase
from sqlalchemy.orm import Mapped
from sqlalchemy import func
from sqlalchemy.orm import mapped_column
from sqlalchemy.orm import relationship

from datetime import date, datetime
from enum import Enum

class Base(DeclarativeBase):
    pass

# Main Input Database
class NOAAInputs(Base):
    __tablename__ = "noaa_inputs"

    input_id:Mapped[int] = mapped_column(primary_key=True)
    date_est:Mapped[date] = mapped_column(Date(), unique=True)
    log_timestamp_utc:Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.timezone("UTC", func.now()))

    date_est_lag1:Mapped[date] = mapped_column(Date())
    tmax_lag1:Mapped[float]
    tmin_lag1:Mapped[float]
    day_count_lag1:Mapped[int]
    night_count_lag1:Mapped[int]

    date_est_lag2:Mapped[date] = mapped_column(Date())
    tmax_lag2:Mapped[float]
    tmin_lag2:Mapped[float]
    day_count_lag2:Mapped[int]
    night_count_lag2:Mapped[int]

    date_est_lag3:Mapped[date] = mapped_column(Date())
    tmax_lag3:Mapped[float]
    tmin_lag3:Mapped[float]
    day_count_lag3:Mapped[int]
    night_count_lag3:Mapped[int]

    date_est_lag4:Mapped[date] = mapped_column(Date())
    tmax_lag4:Mapped[float]
    tmin_lag4:Mapped[float]
    day_count_lag4:Mapped[int]
    night_count_lag4:Mapped[int]

    date_est_lag5:Mapped[date] = mapped_column(Date())
    tmax_lag5:Mapped[float]
    tmin_lag5:Mapped[float]
    day_count_lag5:Mapped[int]
    night_count_lag5:Mapped[int]

    date_est_lag6:Mapped[date] = mapped_column(Date())
    tmax_lag6:Mapped[float]
    tmin_lag6:Mapped[float]
    day_count_lag6:Mapped[int]
    night_count_lag6:Mapped[int]

    model_predictions:Mapped[List["ModelPredictions"]] = relationship(back_populates="input_data", cascade="all, delete-orphan", passive_deletes=True)
    actual_weather:Mapped[List["ActualWeather"]] = relationship(back_populates="input_data", cascade="all, delete-orphan", passive_deletes=True)

    def __repr__(self):
        return (
            f"NOAAInputs(input_id={self.input_id}, date_est={self.date_est}, log_timestamp={self.log_timestamp_utc}"
            f" tmax_lag1={self.tmax_lag1}, tmin_lag1={self.tmin_lag1}, day_count_lag1={self.day_count_lag1}, night_count_lag1={self.night_count_lag1}"
            f" tmax_lag2={self.tmax_lag2}, tmin_lag2={self.tmin_lag2}, day_count_lag2={self.day_count_lag2}, night_count_lag2={self.night_count_lag2}"
            f" tmax_lag3={self.tmax_lag3}, tmin_lag3={self.tmin_lag3}, day_count_lag3={self.day_count_lag3}, night_count_lag3={self.night_count_lag3}"
            f" tmax_lag4={self.tmax_lag4}, tmin_lag4={self.tmin_lag4}, day_count_lag4={self.day_count_lag4}, night_count_lag4={self.night_count_lag4}"
            f" tmax_lag5={self.tmax_lag5}, tmin_lag5={self.tmin_lag5}, day_count_lag5={self.day_count_lag5}, night_count_lag5={self.night_count_lag5}"
            f" tmax_lag6={self.tmax_lag6}, tmin_lag6={self.tmin_lag6}, day_count_lag6={self.day_count_lag6}, night_count_lag6={self.night_count_lag6})"
        )

# True Data
class ActualWeather(Base):
    __tablename__ = "actual_weather"

    actual_weather_id:Mapped[int] = mapped_column(primary_key=True)
    date_est:Mapped[date] = mapped_column(Date(), unique=True)
    log_timestamp_utc:Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.timezone("UTC", func.now()))
    tmax:Mapped[float]
    tmin:Mapped[float]

    input_id:Mapped[int] = mapped_column(ForeignKey("noaa_inputs.input_id", ondelete="CASCADE"))
    input_data:Mapped["NOAAInputs"] = relationship(back_populates="actual_weather")

    def __repr__(self):
        return (
            f"ActualWeather(actual_weather={self.actual_weather_id}, date_est={self.date_est}, log_timestamp_est={self.log_timestamp_est}, tmax={self.tmax}, tmin={self.tmin}, input_id={self.input_id})"
        )

# Model Prediction Databases
class ModelTypes(Enum):
    PERSISTENCE = "persistence"
    CLIMATOLOGICAL = "climatological"
    LINEAR = "linear"
    XGBOOST = "xgboost"
    LSTM = "lstm"

class ModelPredictions(Base):
    __tablename__ = "model_predictions"
    __table_args__ = (
        UniqueConstraint(
            "input_id",
            "model_type",
            name="unique_input_model_pair"
        ),
    )

    prediction_id:Mapped[int] = mapped_column(primary_key=True)
    model_type:Mapped["ModelTypes"] = mapped_column(
        SQLEnum(ModelTypes, values_callable=lambda obj: [e.value for e in obj])
    )
    input_id:Mapped[int] = mapped_column(ForeignKey("noaa_inputs.input_id", ondelete="CASCADE"))
    log_timestamp_utc:Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.timezone("UTC", func.now()))
    pred_tmax:Mapped[float]
    pred_tmin:Mapped[float]

    input_data:Mapped["NOAAInputs"] = relationship(back_populates="model_predictions")

    def __repr__(self):
        return (
            f"ModelPredictions(prediction_id={self.prediction_id}, input_id={self.input_id}, log_timestamp_utc={self.log_timestamp_utc}, model_type={self.model_type}, pred_tmax={self.pred_tmax}, pred_tmin={self.pred_tmin})"
        )