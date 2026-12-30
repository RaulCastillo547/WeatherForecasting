from ..dependencies import create_async_session
from ...db.database_models import ModelPredictions, NOAAInputs, ActualWeather, ModelTypes
from ..schemas import AvailableDatesOut, TrueWeatherOut

from fastapi import APIRouter, Path, Depends, HTTPException, status
from fastapi.responses import RedirectResponse

from sqlalchemy import select, func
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
    prefix="/true_weather",
    tags=["True Weather"]
)

@router.get("/all_available_dates")
async def retrieve_all_dates(
    session:Annotated[AsyncSession, Depends(create_async_session)]
):
    # Search database
    stmt = select(ActualWeather.date_est).order_by(ActualWeather.date_est)
    retrieved_session = await session.scalars(stmt)
    retrieved_dates = retrieved_session.all()

    # Raise error if database lacks entries
    if (len(retrieved_dates) <= 0):
        raise HTTPException(status.HTTP_500_INTERNAL_SERVER_ERROR, "No true weather temperatures have been captured yet")

    output = {"all_dates": retrieved_dates}
    return AvailableDatesOut(**output)

@router.get("/latest", response_model=TrueWeatherOut)
async def retrieve_latest_true_weather(
    session:Annotated[AsyncSession, Depends(create_async_session)]
) -> RedirectResponse:
    # Search database for max date
    stmt = (
        select(func.max(ActualWeather.date_est))
    )
    max_date = await session.scalar(stmt)

    # Raise error if database lacks
    if (max_date is None):
        raise HTTPException(status.HTTP_500_INTERNAL_SERVER_ERROR, "No predictions have been captured yet")

    relative_url = router.url_path_for("retrieve_true_weather", date=max_date)
    return RedirectResponse(relative_url)

@router.get("/{date}")
async def retrieve_true_weather(
    date:Annotated[datetime.date, Path(description="Date in YYYY-MM-DD format")],
    session:Annotated[AsyncSession, Depends(create_async_session)]
) -> TrueWeatherOut:
    # Search for date
    stmt = (
        select(ActualWeather)
        .where(ActualWeather.date_est == date)
    )
    true_weather_record = await session.scalar(stmt)

    if (true_weather_record is None):
        raise HTTPException(status.HTTP_404_NOT_FOUND, "Date not found")

    output = {
        "date": true_weather_record.date_est,
        "log_timestamp_utc": true_weather_record.log_timestamp_utc,
        "tmax": true_weather_record.tmax,
        "tmin": true_weather_record.tmin
    }

    return TrueWeatherOut(**output)