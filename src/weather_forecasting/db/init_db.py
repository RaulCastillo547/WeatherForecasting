from .session import engine
from .database_models import Base

def init_db():
    Base.metadata.create_all(engine)
    # Base.metadata.drop_all(engine)

if __name__ == "__main__":
    init_db()