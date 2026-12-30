from ...db.database_models import NOAAInputs, ModelPredictions, ModelTypes, ActualWeather
from ..dependencies import create_async_session

from fastapi import APIRouter, Path, Depends, Request, HTTPException, status
from fastapi.responses import RedirectResponse, HTMLResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates

from sqlalchemy import select, func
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
    return templates.TemplateResponse(
        request=request, name="daily_predictions.html", context={}
    )