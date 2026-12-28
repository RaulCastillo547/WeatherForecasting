from ..dependencies import create_async_session
from ...db.database_models import ModelPredictions, NOAAInputs, ActualWeather, ModelTypes

from fastapi import APIRouter, Path, Depends, HTTPException, status
from fastapi.responses import RedirectResponse

from sqlalchemy import select
from sqlalchemy.orm import selectinload
from sqlalchemy.ext.asyncio import AsyncSession

import datetime
import logging
import os
from typing import Annotated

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
    format="{levelname} ({filename}:{funcName}):\t{message}",
    style="{",
    datefmt="%Y-%m-%d %H:%M",
    level=level,
)

if (not valid_log):
    logger.warning(f"{LOG_LEVEL} is not a valid log state; INFO will be set instead")

router = APIRouter(
    prefix="/predictions",
    tags=["prediction"]
)

@router.get("/latest")
async def retrieve_latest_prediction(
    session:Annotated[AsyncSession, Depends(create_async_session)]
):
    # Search database
    stmt = select(NOAAInputs.date_est)
    retrieved_session = await session.scalars(stmt)
    retrieved_dates = retrieved_session.all()

    if (len(retrieved_dates) <= 0):
        raise HTTPException(status.HTTP_500_INTERNAL_SERVER_ERROR, "No predictions have been captured yet")

    relative_url = router.url_path_for("retrieve_prediction", date=max(retrieved_dates))
    return RedirectResponse(relative_url)

@router.get("/{date}")
async def retrieve_prediction(
    date:Annotated[datetime.date, Path(description="Date in YYYY-MM-DD format")],
    session:Annotated[AsyncSession, Depends(create_async_session)]
):      
    # Search for date
    stmt = select(NOAAInputs).where(NOAAInputs.date_est == date).options(selectinload(NOAAInputs.model_predictions))
    retrieved_session = await session.scalars(stmt)
    retrieved_row = retrieved_session.first()

    # If date not found, output 404
    if (retrieved_row is None):
        raise HTTPException(status.HTTP_404_NOT_FOUND, "Date not found")
    
    # Return Each Model Value
    associated_model_predictions = retrieved_row.model_predictions
    all_model_names = list(map(lambda x: x.value, list(ModelTypes)))
    model_to_pred_temps = {model_name:{"log_timestamp_utc": None, "pred_TMAX": None, "pred_TMIN": None} for model_name in all_model_names}
    
    for model_prediction in associated_model_predictions:
        curr_model_name = model_prediction.model_type.value
        model_to_pred_temps[curr_model_name]["pred_TMAX"] = model_prediction.pred_tmax
        model_to_pred_temps[curr_model_name]["pred_TMIN"] = model_prediction.pred_tmin
        model_to_pred_temps[curr_model_name]["log_timestamp_utc"] = model_prediction.log_timestamp_utc
    
    return {
        "date": date,
        "model_predictions": model_to_pred_temps.copy()
    }