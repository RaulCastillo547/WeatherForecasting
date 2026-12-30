from fastapi import APIRouter, HTTPException, status
from fastapi.responses import RedirectResponse

router = APIRouter(
    prefix="/homepage",
    tags=["Homepage"]
)
@router.get("/latest")
async def main_page():
    raise HTTPException(status.HTTP_501_NOT_IMPLEMENTED, "Haven't implemented the frontend yet")

@router.get("/{date}")
async def show_predictions():
    return {"Output": "Temporary"}