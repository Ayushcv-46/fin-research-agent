from sqlalchemy import text
from db.session import get_db_session


def check_db_connection() -> bool:
    try:
        with get_db_session() as session:
            session.execute(text("SELECT 1"))
        return True
    except Exception:
        return False
