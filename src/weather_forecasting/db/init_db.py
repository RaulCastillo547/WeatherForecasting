from .session import engine, SessionLocal
from .database_models import Base, NOAA_Inputs, Actual_Weather, Model_Types, Model_Predictions
from sqlalchemy import select, update, delete, insert

def init_db():
    Base.metadata.create_all(engine)

def reset_db():
    Base.metadata.drop_all(engine)

# def insert_stuff():
#     with SessionLocal() as session:
#         points = []
#         for i in range(15):
#             curr_point = {"x": i, "y": 2*i - 10}
#             points.append(curr_point)

#         new_ids = session.execute(
#             insert(LinearTable).returning(LinearTable.input_id),
#             points
#         )
#         print(new_ids.mappings().all())
#         session.flush()
#         session.commit()

# def read_stuff():
#     with SessionLocal() as session:
#         stmt = select(LinearTable.input_id, LinearTable.x, LinearTable.y).where(LinearTable.input_id.in_((3, 5, 10)))
#         rows = session.execute(stmt)
#         print(rows.mappings().all())

# def delete_stuff():
#     with SessionLocal() as session:
#         stmt = delete(LinearTable).where(LinearTable.input_id.in_((3, 4, 7))).returning(LinearTable)
#         rows = session.execute(stmt)
#         session.flush()
#         session.commit()
#         print(rows.mappings().all())

if __name__ == "__main__":
    init_db()