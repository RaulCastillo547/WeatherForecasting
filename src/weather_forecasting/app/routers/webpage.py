from ...db.database_models import NOAAInputs, ModelPredictions, ModelTypes, ActualWeather
from ..dependencies import create_async_session

from fastapi import APIRouter, Path, Depends, Request, HTTPException, status
from fastapi.responses import RedirectResponse, HTMLResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates

from sqlalchemy import select, func
from sqlalchemy.orm import selectinload
from sqlalchemy.ext.asyncio import AsyncSession

import datetime
from typing import Annotated

router = APIRouter(
    prefix="/homepage",
    tags=["Homepage"]
)


templates = Jinja2Templates(directory="frontend/templates")
@router.get("/latest")
async def latest_prediction_page(
    session: Annotated[AsyncSession, Depends(create_async_session)]
):
    stmt = select(func.max(NOAAInputs.date_est))
    max_date = await session.scalar(stmt)

    if max_date is None:
        raise HTTPException(status.HTTP_500_INTERNAL_SERVER_ERROR, "No predictions have been captured yet")

    relative_url = router.url_path_for("prediction_page_for_date", date=max_date)
    return RedirectResponse(relative_url)

@router.get("/{date}", response_class=HTMLResponse)
async def prediction_page_for_date(
    date: Annotated[datetime.date, Path(description="Date in YYYY-MM-DD format")],
    session: Annotated[AsyncSession, Depends(create_async_session)],
    request: Request
):
    # Initialize Context Values
    context = {
        "date": date,
        "prev_date": date - datetime.timedelta(days=1),
        "next_date": date + datetime.timedelta(days=1),
        "min_date": None,
        "max_date": None,
        "true_temperatures": {
            "tmax": None,
            "tmin": None
        },
        "predicted_temperatures": {
            model_name: {
                "tmax": None,
                "tmin": None
            } for model_name in list(map(lambda x: x.value, list(ModelTypes)))
        },
        "warnings": []
    }

    # Get Min and Max Values
    noaa_min_max_stmt = (
        select(func.max(NOAAInputs.date_est).label("date_max"), func.min(NOAAInputs.date_est).label("date_min"))
    )
    noaa_min_max_output = await session.execute(noaa_min_max_stmt)
    noaa_min_max_values = noaa_min_max_output.first()
    
    if (noaa_min_max_values is not None):
        context["min_date"] = noaa_min_max_values.date_min
        context["max_date"] = noaa_min_max_values.date_max

    # Get NOAA Inputs
    noaa_stmt = (
        select(NOAAInputs)
        .where(NOAAInputs.date_est == date)
        .options(selectinload(NOAAInputs.model_predictions))
    )
    noaa_output = await session.scalars(noaa_stmt)
    noaa_row = noaa_output.first()

    if (noaa_row is None):
        context["warnings"].append(f"Date falls outside of available predictions. Please revert back to dates between {context["min_date"]} and {context["max_date"]}")
        return templates.TemplateResponse(
            request=request, name="daily_predictions.html", context=context
        )

    actual_weather_stmt = (
        select(ActualWeather)
        .where(ActualWeather.date_est == date)
    )
    actual_weather_output = await session.scalars(actual_weather_stmt)
    actual_weather_row = actual_weather_output.first()

    if (actual_weather_row is not None):
        context["true_temperatures"]["tmax"] = actual_weather_row.tmax
        context["true_temperatures"]["tmin"] = actual_weather_row.tmin

    model_predictions_rows = noaa_row.model_predictions

    if (model_predictions_rows is not None):
        for row in model_predictions_rows:
            model_name = row.model_type.value
            context["predicted_temperatures"][model_name]["tmax"] = row.pred_tmax
            context["predicted_temperatures"][model_name]["tmin"] = row.pred_tmin

    print(context)

    return templates.TemplateResponse(
        request=request, name="daily_predictions.html", context=context
    )