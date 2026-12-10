"""
Stages:
- Extract
    - Take data from NOAA API

- Transform
    - Convert NOAA API into a readable pandas dataframe

- Transform
    - Provide Dataframe to each model to retrieve predictions

- Load
    - Load Input Data and Model Predictions into A SQL database
"""

from ..db.database_models import NOAAInputs, ActualWeather, ModelTypes, ModelPredictions
from ..db.session import SessionLocal
from .model_wrappers import PersistenceModel, ClimatologicalModel, LinearModel, XGBoostModel, LSTMModel

import requests
import pandas as pd

from sqlalchemy import select, delete, insert, update, func, and_, or_
from sqlalchemy.exc import SQLAlchemyError, IntegrityError

from datetime import timedelta, datetime, UTC
from zoneinfo import ZoneInfo
import logging
import os
import sys
import time

LOG_LEVEL = os.environ.get('LOG_LEVEL', 'INFO').upper()
valid_log = True
match (LOG_LEVEL):
    case 'CRITICAL':
        level = logging.CRITICAL
    case 'ERROR':
        level = logging.ERROR
    case 'WARNING':
        level = logging.WARNING
    case 'INFO':
        level = logging.INFO
    case 'DEBUG':
        level = logging.DEBUG
    case 'NOTSET':
        level = logging.NOTSET
    case _:
        level = logging.INFO
        valid_log = False

logger = logging.getLogger(__name__)
logging.basicConfig(
    format="{asctime} | {levelname} | {message}",
    style="{",
    datefmt="%Y-%m-%d %H:%M",
    level=level,
)

if (not valid_log):
    logger.warning(f"{LOG_LEVEL} is not a valid log state; INFO will be set instead")
    
ETL_RUN_DATETIME = datetime.now(ZoneInfo('America/New_York'))

# Extract Weather
def extract_from_api(url):
    for i in range(5):
        delay_time = 0.5*(4**(i))
        
        try:
            logger.info("(extract_from_api) Gather from API")
            curr_weather_gov_response = requests.get(
                url, timeout=30
            )
            curr_weather_gov_response.raise_for_status()
            break
        except requests.exceptions.HTTPError as e:
            logger.error(f'(extract_from_api) HTTP Error: {e.args[0]}')
        except requests.exceptions.Timeout as e:
            logger.error("(extract_from_api) Timeout Error (Request Took Too Long)")
        except requests.exceptions.ConnectionError as e:
            logger.error("(extract_from_api) Connection Error")
        except requests.exceptions.RequestException as e:
            logger.error("(extract_from_api) Exception Request Error")

        logger.error(f"(extract_from_api) Wait {delay_time}s")
        time.sleep(delay_time)
        logger.error(f"(extract_from_api) Trying Again...")

    else:
        sys.exit("(extract_from_api) Could Not Connect to weather.gov API")

    return curr_weather_gov_response

def extract_weather():
    # Check if current_date is present
    try:
        with SessionLocal() as session:
            stmt = select(NOAAInputs).where(NOAAInputs.date_est == ETL_RUN_DATETIME.date())
            retrieved_row = session.scalars(stmt).first()

        if (retrieved_row is not None):
            recent_values = {
                retrieved_row.date_est_lag1: {"TMAX": retrieved_row.tmax_lag1, "TMIN": retrieved_row.tmin_lag1, "day_count": retrieved_row.day_count_lag1, "night_count": retrieved_row.night_count_lag1},
                retrieved_row.date_est_lag2: {"TMAX": retrieved_row.tmax_lag2, "TMIN": retrieved_row.tmin_lag2, "day_count": retrieved_row.day_count_lag2, "night_count": retrieved_row.night_count_lag2},
                retrieved_row.date_est_lag3: {"TMAX": retrieved_row.tmax_lag3, "TMIN": retrieved_row.tmin_lag3, "day_count": retrieved_row.day_count_lag3, "night_count": retrieved_row.night_count_lag3},
                retrieved_row.date_est_lag4: {"TMAX": retrieved_row.tmax_lag4, "TMIN": retrieved_row.tmin_lag4, "day_count": retrieved_row.day_count_lag4, "night_count": retrieved_row.night_count_lag4},
                retrieved_row.date_est_lag5: {"TMAX": retrieved_row.tmax_lag5, "TMIN": retrieved_row.tmin_lag5, "day_count": retrieved_row.day_count_lag5, "night_count": retrieved_row.night_count_lag5},
                retrieved_row.date_est_lag6: {"TMAX": retrieved_row.tmax_lag6, "TMIN": retrieved_row.tmin_lag6, "day_count": retrieved_row.day_count_lag6, "night_count": retrieved_row.night_count_lag6}
            }
            output_df = pd.DataFrame(recent_values)
            logger.info(f"(extract_weather) TMAX/TMIN For Last 6 Days:\n{output_df}")
            logger.info(f"(extract_weather) Data Retrieved From Logged Data: {retrieved_row.input_id}")
            return output_df, retrieved_row.input_id

    except SQLAlchemyError as e:
        logger.error(f"(extract_weather) {e}")
        sys.exit("(extract_weather) Misc. Database Error")
    
    # Get Current Day Timestamps
    start_date = (ETL_RUN_DATETIME - timedelta(days=6)).replace(hour=0, minute=0, second=0, microsecond=0)
    end_date = (ETL_RUN_DATETIME - timedelta(days=1)).replace(hour=23, minute=59, second=59, microsecond=0)

    start_timestamp = start_date.strftime('%FT%T%:z').replace(':', '%3A').replace('+', '%2B')
    end_timestamp = end_date.strftime('%FT%T%:z').replace(':', '%3A').replace('+', '%2B')

    START_URL = f'https://api.weather.gov/stations/KTPA/observations?start={start_timestamp}&end={end_timestamp}'

    logger.info(f"(extract_weather) Current Datetime: {ETL_RUN_DATETIME}")
    logger.info(f"(extract_weather) Starting Date: {start_date}")
    logger.debug(f"(extract_weather) Starting Timestamp: {start_timestamp}")
    logger.info(f"(extract_weather) Ending Date: {end_date}")
    logger.debug(f"(extract_weather) Ending Timestamp: {end_timestamp}")
    logger.debug(f"(extract_weather) Initial URL: {START_URL}")

    # Collect Temperature Data
    # Potential Errors: Retrieval Failure (Add exponential backoff)
    curr_weather_gov_response = extract_from_api(START_URL)
    curr_json = curr_weather_gov_response.json()

    all_weather_gov_data = []
    while (curr_weather_gov_response.status_code == 200 and len(curr_json['features']) > 0):
        
        for data in curr_json['features']:
            utc_timestamp = data['properties']['timestamp']
            est_datetime = datetime.fromisoformat(utc_timestamp).astimezone(ZoneInfo('America/New_York'))
            if (data['properties']['temperature']['value'] is not None):
                all_weather_gov_data.append(            
                    {
                        'est_timestamp': est_datetime,
                        'temperature_farenheit': data['properties']['temperature']['value']*9/5 + 32 if data['properties']['temperature']['value'] is not None else None,
                    }
                )

        curr_weather_gov_response = extract_from_api(curr_json['pagination']['next'])
        curr_json = curr_weather_gov_response.json()

    # Aggregate Data Into TMAX and TMIN Values and Convert Into Pandas
    curr_date = ETL_RUN_DATETIME.date()
    date_lag1 = (ETL_RUN_DATETIME.date() - timedelta(days=1))
    date_lag2 = (ETL_RUN_DATETIME.date() - timedelta(days=2))
    date_lag3 = (ETL_RUN_DATETIME.date() - timedelta(days=3))
    date_lag4 = (ETL_RUN_DATETIME.date() - timedelta(days=4))
    date_lag5 = (ETL_RUN_DATETIME.date() - timedelta(days=5))
    date_lag6 = (ETL_RUN_DATETIME.date() - timedelta(days=6))

    recent_values = {
        date_lag1: {"TMAX": -9999, "TMIN": 9999, "day_count": 0, "night_count": 0},
        date_lag2: {"TMAX": -9999, "TMIN": 9999, "day_count": 0, "night_count": 0},
        date_lag3: {"TMAX": -9999, "TMIN": 9999, "day_count": 0, "night_count": 0},
        date_lag4: {"TMAX": -9999, "TMIN": 9999, "day_count": 0, "night_count": 0},
        date_lag5: {"TMAX": -9999, "TMIN": 9999, "day_count": 0, "night_count": 0},
        date_lag6: {"TMAX": -9999, "TMIN": 9999, "day_count": 0, "night_count": 0}
    }

    for datapoint in all_weather_gov_data:
        est_datetime = datapoint["est_timestamp"]
        est_date = est_datetime.date()
        if ((ETL_RUN_DATETIME.date() - timedelta(days=6)) <= est_date and est_date <= (ETL_RUN_DATETIME.date() - timedelta(days=1))):
            recent_values[est_date]["TMAX"] = max(datapoint["temperature_farenheit"], recent_values[est_date]["TMAX"]) if (recent_values[est_date]["day_count"] + recent_values[est_date]["night_count"]) != 0 else datapoint["temperature_farenheit"]
            recent_values[est_date]["TMIN"] = min(datapoint["temperature_farenheit"], recent_values[est_date]["TMIN"]) if (recent_values[est_date]["day_count"] + recent_values[est_date]["night_count"]) != 0 else datapoint["temperature_farenheit"]
            
            if (6 <= est_datetime.hour and est_datetime.hour <= 18):
                recent_values[est_date]["day_count"] += 1
            else:
                recent_values[est_date]["night_count"] += 1

    output_df = pd.DataFrame(recent_values)
    logger.info(f"(extract_weather) TMAX/TMIN For Last 6 Days:\n{output_df}")

    # Load Data into Supabase if not present
    with SessionLocal() as session:
        try:
            related_input_ids = session.scalars(
                insert(NOAAInputs).returning(NOAAInputs.input_id),
                {
                    "date_est": curr_date,

                    "date_est_lag1": date_lag1,
                    "tmax_lag1": recent_values[date_lag1]["TMAX"],
                    "tmin_lag1": recent_values[date_lag1]["TMIN"],
                    "day_count_lag1": recent_values[date_lag1]["day_count"],
                    "night_count_lag1": recent_values[date_lag1]["night_count"],

                    "date_est_lag2": date_lag2,
                    "tmax_lag2": recent_values[date_lag2]["TMAX"],
                    "tmin_lag2": recent_values[date_lag2]["TMIN"],
                    "day_count_lag2": recent_values[date_lag2]["day_count"],
                    "night_count_lag2": recent_values[date_lag2]["night_count"],

                    "date_est_lag3": date_lag3,
                    "tmax_lag3": recent_values[date_lag3]["TMAX"],
                    "tmin_lag3": recent_values[date_lag3]["TMIN"],
                    "day_count_lag3": recent_values[date_lag3]["day_count"],
                    "night_count_lag3": recent_values[date_lag3]["night_count"],

                    "date_est_lag4": date_lag4,
                    "tmax_lag4": recent_values[date_lag4]["TMAX"],
                    "tmin_lag4": recent_values[date_lag4]["TMIN"],
                    "day_count_lag4": recent_values[date_lag4]["day_count"],
                    "night_count_lag4": recent_values[date_lag4]["night_count"],

                    "date_est_lag5": date_lag5,
                    "tmax_lag5": recent_values[date_lag5]["TMAX"],
                    "tmin_lag5": recent_values[date_lag5]["TMIN"],
                    "day_count_lag5": recent_values[date_lag5]["day_count"],
                    "night_count_lag5": recent_values[date_lag5]["night_count"],

                    "date_est_lag6": date_lag6,
                    "tmax_lag6": recent_values[date_lag6]["TMAX"],
                    "tmin_lag6": recent_values[date_lag6]["TMIN"],
                    "day_count_lag6": recent_values[date_lag6]["day_count"],
                    "night_count_lag6": recent_values[date_lag6]["night_count"],
                }
            ).first()
            session.flush()
            session.commit()
        except IntegrityError as e:
            session.rollback()
            logger.error(f"(extract_weather) {e}")
            sys.exit("(extract_weather) One Input Listing Per Day")
        except SQLAlchemyError as e:
            session.rollback()
            logger.error(f"(extract_weather) {e}")
            sys.exit("(extract_weather) Misc. Database Error")

    # Return dataframe, input_id
    logger.info(f"(extract_weather) Data Retrieved From API Data: {related_input_ids}")
    return output_df, related_input_ids

# Create & Load Outputs
def log_previous_weather(api_df, input_id):
    date_lag1 = (ETL_RUN_DATETIME.date() - timedelta(days=1))
    date_lag2 = (ETL_RUN_DATETIME.date() - timedelta(days=2))
    date_lag3 = (ETL_RUN_DATETIME.date() - timedelta(days=3))
    date_lag4 = (ETL_RUN_DATETIME.date() - timedelta(days=4))
    date_lag5 = (ETL_RUN_DATETIME.date() - timedelta(days=5))
    date_lag6 = (ETL_RUN_DATETIME.date() - timedelta(days=6))

    try:
        with SessionLocal() as session:
            stmt = select(ActualWeather.date_est)
            present_dates = session.scalars(stmt).all()
    except SQLAlchemyError as e:
        logger.error(e)
        sys.exit("(log_previous_weather) Misc. Database Error")

    logger.info("(log_previous_weather) Gathered Previously Tracked Days")

    for date_lag in [date_lag1, date_lag2, date_lag3, date_lag4, date_lag5, date_lag6]:
        if (date_lag in present_dates):
            continue

        with SessionLocal() as session:
            try:
                session.execute(
                    insert(ActualWeather),
                    {
                        "date_est": date_lag,
                        "tmax": api_df.loc["TMAX", date_lag],
                        "tmin": api_df.loc["TMIN", date_lag],
                        "input_id": input_id
                    }
                )
                session.flush()
                session.commit()
            except IntegrityError as e:
                session.rollback()
                logger.error(f"(log_previous_weather) {e}")
                sys.exit("(log_previous_weather) One Input Listing Per Day")
            except SQLAlchemyError as e:
                session.rollback()
                logger.error(f"(log_previous_weather) {e}")
                sys.exit("(log_previous_weather) Misc. Database Error")

        logger.info(f"(log_previous_weather) Updated TMAX/TMIN Values for {date_lag.isoformat()}")
    logger.info("(log_previous_weather) Updated Record of True TMAX and TMIN Values for Previous Days")

def persistence_inference(api_df, input_id):
    # Init wrapper
    model = PersistenceModel()
    
    # Check if Present
    retrieved_row = None
    with SessionLocal() as session:
        try:
            stmt = select(ModelPredictions).where(and_(
                ModelPredictions.input_id == input_id,
                ModelPredictions.model_type == model.model_name
            ))
            retrieved_row = session.scalars(stmt).first()
        except SQLAlchemyError as e:
            logger.error(f"(persistence_inference) {e}")
            sys.exit("(persistence_inference) Misc. Database Error")

    if (retrieved_row is not None):
        predictions = {"pred_TMAX": retrieved_row.pred_tmax, "pred_TMIN": retrieved_row.pred_tmin}
        logger.info("(persistence_inference) Retrieved Model Predictions")
        logger.info(f"Persistence Model Predictions:\n-TMAX: {predictions['pred_TMAX']}\n-TMIN: {predictions['pred_TMIN']}")
        return
    
    # Run wrapper
    predictions = model.forecast(api_df)
    
    # Load data to supabase if not present
    with SessionLocal() as session:
        try:
            session.execute(
                insert(ModelPredictions),
                {
                    "model_type": model.model_name,
                    "input_id": input_id,
                    "pred_tmax": predictions['pred_TMAX'],
                    "pred_tmin": predictions['pred_TMIN']
                }
            )
            session.flush()
            session.commit()
        except IntegrityError as e:
            session.rollback()
            logger.error(f"(persistence_inference) {e}")
            sys.exit("(persistence_inference) Cannot Repeat Model Predictions for the Same Day")
        except SQLAlchemyError as e:
            session.rollback()
            logger.error(f"(persistence_inference) {e}")
            sys.exit("(persistence_inference) Misc. Database Error")

    # Return Predictions for Logging
    logger.info("(persistence_inference) Inserted New Model Predictions")
    logger.info(f"(persistence_inference) Persistence Baseline Predictions:\n-TMAX: {predictions['pred_TMAX']}\n-TMIN: {predictions['pred_TMIN']}")

def climatological_inference(api_df, input_id):
    # Init wrapper
    model = ClimatologicalModel(r'./artifacts/climatological/climatological_model.csv')

    # Check if Present
    retrieved_row = None
    with SessionLocal() as session:
        try:
            stmt = select(ModelPredictions).where(and_(
                ModelPredictions.input_id == input_id,
                ModelPredictions.model_type == model.model_name
            ))
            retrieved_row = session.scalars(stmt).first()
        except SQLAlchemyError as e:
            logger.error(f"(climatological_inference) {e}")
            sys.exit("(climatological_inference) Misc. Database Error")

    if (retrieved_row is not None):
        predictions = {"pred_TMAX": retrieved_row.pred_tmax, "pred_TMIN": retrieved_row.pred_tmin}
        logger.info("(climatological_inference) Retrieved Model Predictions")
        logger.info(f"(climatological_inference) Climatological Baseline Predictions:\n-TMAX: {predictions['pred_TMAX']}\n-TMIN: {predictions['pred_TMIN']}")
        return

    # Run through wrapper
    predictions = model.forecast(api_df)

    # Load data to supabase if not present
    with SessionLocal() as session:
        try:
            session.execute(
                insert(ModelPredictions),
                {
                    "model_type": model.model_name,
                    "input_id": input_id,
                    "pred_tmax": predictions['pred_TMAX'],
                    "pred_tmin": predictions['pred_TMIN']
                }
            )
            session.flush()
            session.commit()
        except IntegrityError as e:
            session.rollback()
            logger.error(f"(climatological_inference) {e}")
            sys.exit("(climatological_inference) Cannot Repeat Model Predictions for the Same Day")
        except SQLAlchemyError as e:
            session.rollback()
            logger.error(f"(climatological_inference) {e}")
            sys.exit("(climatological_inference) Misc. Database Error")

    # Return Predictions for Logging
    logger.info("(climatological_inference) Inserted New Model Predictions")
    logger.info(f"(climatological_inference) Climatological Model Predictions:\n-TMAX: {predictions['pred_TMAX']}\n-TMIN: {predictions['pred_TMIN']}")

def linear_inference(api_df, input_id):
    # Init wrapper
    model = LinearModel(r'./artifacts/linear/linear_model.joblib')

    # Check if Present
    retrieved_row = None
    with SessionLocal() as session:
        try:
            stmt = select(ModelPredictions).where(and_(
                ModelPredictions.input_id == input_id,
                ModelPredictions.model_type == model.model_name
            ))
            retrieved_row = session.scalars(stmt).first()
        except SQLAlchemyError as e:
            logger.error(f"(linear_inference) {e}")
            sys.exit("(linear_inference) Misc. Database Error")

    if (retrieved_row is not None):
        predictions = {"pred_TMAX": retrieved_row.pred_tmax, "pred_TMIN": retrieved_row.pred_tmin}
        logger.info("(linear_inference) Retrieved Model Predictions")
        logger.info(f"(linear_inference) Linear Model Predictions:\n-TMAX: {predictions['pred_TMAX']}\n-TMIN: {predictions['pred_TMIN']}")
        return

    # Run wrapper
    predictions = model.forecast(api_df)

    # Load data to supabase if not present
    with SessionLocal() as session:
        try:
            session.execute(
                insert(ModelPredictions),
                {
                    "model_type": model.model_name,
                    "input_id": input_id,
                    "pred_tmax": predictions['pred_TMAX'],
                    "pred_tmin": predictions['pred_TMIN']
                }
            )
            session.flush()
            session.commit()
        except IntegrityError as e:
            session.rollback()
            logger.error(f"(linear_inference) {e}")
            sys.exit("(linear_inference) Cannot Repeat Model Predictions for the Same Day")
        except SQLAlchemyError as e:
            session.rollback()
            logger.error(f"(linear_inference) {e}")
            sys.exit("(linear_inference) Misc. Database Error")

    # Return Predictions for Logging
    logger.info("(linear_inference) Inserted New Model Predictions")
    logger.info(f"(linear_inference) Linear Model Predictions:\n-TMAX: {predictions['pred_TMAX']}\n-TMIN: {predictions['pred_TMIN']}")

def xgboost_inference(api_df, input_id):
    # Init wrapper
    model = XGBoostModel(r'./artifacts/xgboost/xgbregressor_model.json')
    
    # Check if Present
    retrieved_row = None
    with SessionLocal() as session:
        try:
            stmt = select(ModelPredictions).where(and_(
                ModelPredictions.input_id == input_id,
                ModelPredictions.model_type == model.model_name
            ))
            retrieved_row = session.scalars(stmt).first()
        except SQLAlchemyError as e:
            logger.error(f"(xgboost_inference) {e}")
            sys.exit("(xgboost_inference) Misc. Database Error")

    if (retrieved_row is not None):
        predictions = {"pred_TMAX": retrieved_row.pred_tmax, "pred_TMIN": retrieved_row.pred_tmin}
        logger.info("(xgboost_inference) Retrieved Model Predictions")
        logger.info(f"(xgboost_inference) XGBoost Model Predictions:\n-TMAX: {predictions['pred_TMAX']}\n-TMIN: {predictions['pred_TMIN']}")
        return
    
    # Run wrapper
    predictions = model.forecast(api_df)

    # Load data to supabase if not present
    with SessionLocal() as session:
        try:
            session.execute(
                insert(ModelPredictions),
                {
                    "model_type": model.model_name,
                    "input_id": input_id,
                    "pred_tmax": predictions['pred_TMAX'],
                    "pred_tmin": predictions['pred_TMIN']
                }
            )
            session.flush()
            session.commit()
        except IntegrityError as e:
            session.rollback()
            logger.error(f"(xgboost_inference) {e}")
        except SQLAlchemyError as e:
            session.rollback()
            logger.error(f"(xgboost_inference) {e}")

    # Return Predictions for Logging
    logger.info("(xgboost_inference) Inserted New Model Predictions")
    logger.info(f"(xgboost_inference) XGBoost Model Predictions:\n-TMAX: {predictions['pred_TMAX']}\n-TMIN: {predictions['pred_TMIN']}")

def lstm_inference(api_df, input_id):
    # Init wrapper
    model = LSTMModel(r'./artifacts/lstm/lstm_model.pt')

    # Check if Present
    retrieved_row = None
    with SessionLocal() as session:
        try:
            stmt = select(ModelPredictions).where(and_(
                ModelPredictions.input_id == input_id,
                ModelPredictions.model_type == model.model_name
            ))
            retrieved_row = session.scalars(stmt).first()
        except SQLAlchemyError as e:
            logger.error(f"(lstm_inference) {e}")
            sys.exit("(lstm_inference) Misc. Database Error")

    if (retrieved_row is not None):
        predictions = {"pred_TMAX": retrieved_row.pred_tmax, "pred_TMIN": retrieved_row.pred_tmin}
        logger.info("(lstm_inference) Retrieved Model Predictions")
        logger.info(f"(lstm_inference) LSTM Model Predictions:\n-TMAX: {predictions['pred_TMAX']}\n-TMIN: {predictions['pred_TMIN']}")
        return

    # Run wrapper
    predictions = model.forecast(api_df)

    # Load data to supabase if not present
    with SessionLocal() as session:
        try:
            session.execute(
                insert(ModelPredictions),
                {
                    "model_type": model.model_name,
                    "input_id": input_id,
                    "pred_tmax": predictions['pred_TMAX'],
                    "pred_tmin": predictions['pred_TMIN']
                }
            )
            session.flush()
            session.commit()
        except IntegrityError as e:
            session.rollback()
            logger.error(f"(lstm_inference) {e}")
        except SQLAlchemyError as e:
            session.rollback()
            logger.error(f"(lstm_inference) {e}")

    # Return Predictions for Logging
    logger.info("(lstm_inference) Inserted New Model Predictions")
    logger.info(f"(lstm_inference) LSTM Model Predictions:\n-TMAX: {predictions['pred_TMAX']}\n-TMIN: {predictions['pred_TMIN']}")

def run_entire_pipeline():
    api_df, input_id = extract_weather()

    log_previous_weather(api_df, input_id)

    persistence_inference(api_df, input_id)
    
    climatological_inference(api_df, input_id)
    
    linear_inference(api_df, input_id)
    
    xgboost_inference(api_df, input_id)
    
    lstm_inference(api_df, input_id)
