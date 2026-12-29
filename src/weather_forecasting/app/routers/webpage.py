from fastapi import APIRouter, HTTPException, status

router = APIRouter(
    prefix="/homepage",
    tags=["homepage"]
)

@router.get("/")
async def main_page():
    raise HTTPException(status.HTTP_501_NOT_IMPLEMENTED, "Haven't implemented the frontend yet")

# @router.get("/{date}")
# async def show_predictions():
#     return {"Output": "Temporary"}