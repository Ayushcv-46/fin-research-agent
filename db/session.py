# Database session management
from contextlib import contextmanager
import os
from sqlalchemy import create_engine, event, text
from sqlalchemy.orm import sessionmaker
from db.models import Base

DATABASE_URL = os.getenv("DATABASE_URL")
if not DATABASE_URL:
    db_path = os.getenv("SQLITE_DB_PATH", "./data/app.db")
    DATABASE_URL = f"sqlite:///{db_path}"

# Ensure parent directory for sqlite file exists
if DATABASE_URL.startswith("sqlite:///"):
    sqlite_file = DATABASE_URL.replace("sqlite:///", "")
    db_dir = os.path.dirname(sqlite_file)
    if db_dir:
        os.makedirs(db_dir, exist_ok=True)

engine = create_engine(
    DATABASE_URL,
    connect_args={"check_same_thread": False} if DATABASE_URL.startswith("sqlite") else {},
)

if DATABASE_URL.startswith("sqlite"):
    @event.listens_for(engine, "connect")
    def _set_sqlite_pragmas(dbapi_connection, _connection_record):
        cursor = dbapi_connection.cursor()
        cursor.execute("PRAGMA journal_mode=WAL")
        cursor.execute("PRAGMA synchronous=NORMAL")
        cursor.execute("PRAGMA busy_timeout=5000")
        cursor.close()

Base.metadata.create_all(engine)

# Additive SQLite migration for new columns; existing report history
# remains readable when users upgrade the local app/container.
_MIGRATION_COLUMNS = {
    "company_name": "VARCHAR",
    "requested_judge_mode": "VARCHAR",
    "actual_judge_backend": "VARCHAR",
    "actual_model": "VARCHAR",
    "evaluation_status": "VARCHAR",
    "inference_latency_ms": "FLOAT",
    "fallback_reason": "VARCHAR",
    "evaluation_error": "VARCHAR",
    "flagged_issues": "VARCHAR",
}

if DATABASE_URL.startswith("sqlite"):
    with engine.begin() as connection:
        columns = connection.execute(text("PRAGMA table_info(reports)")).fetchall()
        if columns:
            existing = {column[1] for column in columns}
            for col_name, col_type in _MIGRATION_COLUMNS.items():
                if col_name not in existing:
                    connection.execute(text(f"ALTER TABLE reports ADD COLUMN {col_name} {col_type}"))

SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)


@contextmanager
def get_db_session():
    """Yield a SQLAlchemy session with automatic rollback on error and guaranteed close."""
    session = SessionLocal()
    try:
        yield session
    except Exception:
        session.rollback()
        raise
    finally:
        session.close()
