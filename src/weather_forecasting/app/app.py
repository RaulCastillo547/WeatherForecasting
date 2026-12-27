"""
Plan:
- /: Redirect to Sites
- /homepage/{date}: Handles first site
- /predictions/{date}: Outputs Data
"""

from fastapi import FastAPI
from fastapi.responses import RedirectResponse

app = FastAPI()

app.frontend("/homepage", directory="frontend")

@app.get("/")
async def home_page():
    return {"Output": "Hello World!!!!!"}