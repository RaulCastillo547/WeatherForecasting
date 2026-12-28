import uvicorn

def run_server():
    uvicorn.run("weather_forecasting.app.app:app", host="0.0.0.0", port=8000, reload=True)