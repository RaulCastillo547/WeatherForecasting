from fastapi import FastAPI

app = FastAPI()

app.frontend("/homepage", directory="frontend")

@app.get("/")
async def home_page():
    return {"Output": "Hello World!!!!!"}