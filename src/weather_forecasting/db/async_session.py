from sqlalchemy.ext.asyncio import create_async_engine, async_sessionmaker
from dotenv import load_dotenv
import asyncio
import os

load_dotenv()
ASYNC_DATABASE_URL = os.getenv("ASYNC_DATABASE_URL", None)

if ASYNC_DATABASE_URL is None:
    raise EnvironmentError("Missing ASYNC_DATABASE_URL Variable for FastAPI Backend")

async_engine = create_async_engine(ASYNC_DATABASE_URL, echo=False)

async def _check_connection():
    try:
        async with async_engine.connect() as connection:
            print("Async Connection ASYNC_DATABASE_URL Successful!")
    except Exception as e:
        print(f"Failed to Connect: {e}")
        raise e
    finally:
        await async_engine.dispose()

AsyncSessionLocal = async_sessionmaker(async_engine, autoflush=False, autocommit=False)

if __name__ == "__main__":
    asyncio.run(_check_connection())