from fastapi import APIRouter

router = APIRouter(
    prefix="/homepage",
    tags=["homepage"]
)

@router.get("/")
async def main_page():
    return {"Output": "Temporary"}

@router.get("/{date}")
async def show_predictions():
    return {"Output": "Temporary"}