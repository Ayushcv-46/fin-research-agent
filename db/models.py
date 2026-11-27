# Database models
from sqlalchemy import Column, Integer, String, Float, DateTime
from sqlalchemy.orm import declarative_base
import datetime

Base = declarative_base()

class Report(Base):
    __tablename__ = "reports"

    id = Column(Integer, primary_key=True)
    ticker = Column(String, nullable=False)
    company_name = Column(String, nullable=True)
    question = Column(String, nullable=False)
    timestamp = Column(DateTime, default=datetime.datetime.utcnow)
    final_report = Column(String)
    grounding = Column(Float)
    completeness = Column(Float)
    clarity = Column(Float)
    overall = Column(Float)
    retrieval_mode = Column(String)
    judge_mode = Column(String)
    requested_judge_mode = Column(String, nullable=True)
    actual_judge_backend = Column(String, nullable=True)
    actual_model = Column(String, nullable=True)
    evaluation_status = Column(String, nullable=True)
    inference_latency_ms = Column(Float, nullable=True)
    fallback_reason = Column(String, nullable=True)
    evaluation_error = Column(String, nullable=True)
    flagged_issues = Column(String, nullable=True)
