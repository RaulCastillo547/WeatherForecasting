from sqlalchemy.orm import sessionmaker
from sqlalchemy import create_engine

import os

DATABASE_URL = os.getenv("DATABASE_URL", None)

if DATABASE_URL is None:
    raise EnvironmentError("Missing DATABASE_URL variable for ETL Pipeline")

engine = create_engine(DATABASE_URL, echo=False)

def _check_connection():
    try:
        with engine.connect() as connection:
            print("Synchronous Connection Successful!")
    except Exception as e:
        print(f"Failed to Connect: {e}")
        raise e

SessionLocal = sessionmaker(engine, autoflush=False, autocommit=False)

if __name__ == "__main__":
    _check_connection()