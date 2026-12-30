from ..dependencies import create_async_session
from ...db.database_models import ModelPredictions, NOAAInputs, ActualWeather, ModelTypes
from ..schemas import AvailableDatesOut, ModelInputsOut, ModelLagFeature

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
    prefix="/model_inputs",
    tags=["Model Inputs"]
)

@router.get("/all_available_dates")
async def retrieve_all_dates(
    session:Annotated[AsyncSession, Depends(create_async_session)]
) -> AvailableDatesOut:
    # Search Database
    stmt = (
        select(NOAAInputs.date_est)
        .order_by(NOAAInputs.date_est)
        .distinct()
    )

    retrieved_session = await session.scalars(stmt)
    retrieved_dates = retrieved_session.all()

    # Raise error if database lacks entries
    if (len(retrieved_dates) <= 0):
        raise HTTPException(status.HTTP_500_INTERNAL_SERVER_ERROR, "No predictions have been captured yet")

    return {"all_dates": retrieved_dates}

@router.get("/latest", response_model=ModelInputsOut)
async def retrieve_latest_model_inputs(
    session:Annotated[AsyncSession, Depends(create_async_session)]
) -> RedirectResponse:
    # Search Database
    stmt = (
        select(func.max(NOAAInputs.date_est))
    )
    max_date = await session.scalar(stmt)

    # Raise error if database lacks entries
    if (max_date is None):
        raise HTTPException(status.HTTP_500_INTERNAL_SERVER_ERROR, "No model inputs have been found")

    relative_url = router.url_path_for("retrieve_model_inputs", date=max_date)
    return RedirectResponse(relative_url)

@router.get("/{date}")
async def retrieve_model_inputs(
    date:Annotated[datetime.date, Path(description="Date in YYYY-MM-DD format")],
    session:Annotated[AsyncSession, Depends(create_async_session)]
) -> ModelInputsOut:
    # Search for Date
    stmt = (
        select(NOAAInputs)
        .where(NOAAInputs.date_est == date)
    )
    retrieved_session = await session.scalars(stmt)
    retrieved_row = retrieved_session.first()

    # Id date not found, output 404
    if (retrieved_row is None):
        raise HTTPException(status.HTTP_404_NOT_FOUND, "Date not found")

    return ModelInputsOut(
        date=date,
        log_timestamp_utc=retrieved_row.log_timestamp_utc,
        lag1=ModelLagFeature(
            date=retrieved_row.date_est_lag1,
            tmax=retrieved_row.tmax_lag1,
            tmin=retrieved_row.tmin_lag1,
            day_count=retrieved_row.day_count_lag1,
            night_count=retrieved_row.night_count_lag1
        ),
        lag2=ModelLagFeature(
            date=retrieved_row.date_est_lag2,
            tmax=retrieved_row.tmax_lag2,
            tmin=retrieved_row.tmin_lag2,
            day_count=retrieved_row.day_count_lag2,
            night_count=retrieved_row.night_count_lag2
        ),
        lag3=ModelLagFeature(
            date=retrieved_row.date_est_lag3,
            tmax=retrieved_row.tmax_lag3,
            tmin=retrieved_row.tmin_lag3,
            day_count=retrieved_row.day_count_lag3,
            night_count=retrieved_row.night_count_lag3
        ),
        lag4=ModelLagFeature(
            date=retrieved_row.date_est_lag4,
            tmax=retrieved_row.tmax_lag4,
            tmin=retrieved_row.tmin_lag4,
            day_count=retrieved_row.day_count_lag4,
            night_count=retrieved_row.night_count_lag4
        ),
        lag5=ModelLagFeature(
            date=retrieved_row.date_est_lag5,
            tmax=retrieved_row.tmax_lag5,
            tmin=retrieved_row.tmin_lag5,
            day_count=retrieved_row.day_count_lag5,
            night_count=retrieved_row.night_count_lag5
        ),
        lag6=ModelLagFeature(
            date=retrieved_row.date_est_lag6,
            tmax=retrieved_row.tmax_lag6,
            tmin=retrieved_row.tmin_lag6,
            day_count=retrieved_row.day_count_lag6,
            night_count=retrieved_row.night_count_lag6 
        ),
    )