"""
Plan:
- /: Redirect to Sites
- /homepage/{date}: Handles first site
- /predictions/{date}: Outputs Data
"""

from fastapi import FastAPI
from fastapi.responses import RedirectResponse
from fastapi.staticfiles import StaticFiles
from .routers import model_inputs, predicted_weather, true_weather, webpage

app = FastAPI(
    title="ML Weather Forecaster",
    description="Shows the predictions of various ml models overtime",
    contact={
        "name": "Raul Castillo",
        "url": "https://github.com/RaulCastillo547/WeatherForecasting",
        "email": "morales7258@gmail.com"
    }
)

app.include_router(webpage.router)
app.include_router(predicted_weather.router)
app.include_router(true_weather.router)
app.include_router(model_inputs.router)

app.mount("/static", StaticFiles(directory="frontend/static"), name="static")

@app.get("/", include_in_schema=False)
async def base_url_redirect():
    return RedirectResponse("/homepage/latest")