from ..db.async_session import AsyncSessionLocal

async def create_async_session():
    db = AsyncSessionLocal()
    try:
        yield db
    except Exception as e:
        raise e
    finally:
        await db.close()