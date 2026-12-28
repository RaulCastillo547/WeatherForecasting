from fastapi import APIRouter

router = APIRouter(
    prefix="/predictions",
    tags=["prediction"]
)

@router.get("/{date}")
async def retrieve_predictions(date):
    return {"Output": "Temporary"}

@router.get("/")
async def retrieve_latest_predictions(date):
    return {"Output": "Temporary"}