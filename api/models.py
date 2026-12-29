from datetime import datetime
from typing import Optional

from sqlalchemy import DateTime, ForeignKey, SmallInteger, String, func
from sqlalchemy.dialects.postgresql import JSONB
from sqlalchemy.orm import Mapped, mapped_column, relationship

from api.db import Base


class Transaction(Base):
    __tablename__ = "transactions"

    trans_num: Mapped[str] = mapped_column(String(32), primary_key=True)
    trans_time: Mapped[datetime] = mapped_column(DateTime, index=True)
    amt: Mapped[float]
    category: Mapped[str] = mapped_column(String(32), index=True)
    hour: Mapped[int] = mapped_column(SmallInteger)
    day_of_week: Mapped[int] = mapped_column(SmallInteger)
    age: Mapped[float]
    distance_km: Mapped[float]
    hours_since_last_txn: Mapped[Optional[float]]
    txn_count_24h: Mapped[int]
    amt_ratio_to_mean: Mapped[Optional[float]]
    amt_sum_24h: Mapped[float]
    actual_is_fraud: Mapped[Optional[bool]]  # Yalnızca değerlendirme için; gerçek sistemde tahmin anında bilinmez

    predictions: Mapped[list["Prediction"]] = relationship(back_populates="transaction")


class Prediction(Base):
    __tablename__ = "predictions"

    id: Mapped[int] = mapped_column(primary_key=True)
    trans_num: Mapped[str] = mapped_column(ForeignKey("transactions.trans_num"), index=True)
    fraud_probability: Mapped[float]
    prediction: Mapped[str] = mapped_column(String(16))
    risk_level: Mapped[str] = mapped_column(String(16), index=True)
    decision_threshold: Mapped[float]
    model_version: Mapped[str] = mapped_column(String(64))
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())

    transaction: Mapped["Transaction"] = relationship(back_populates="predictions")
    explanation: Mapped[Optional["Explanation"]] = relationship(back_populates="prediction")


class Explanation(Base):
    __tablename__ = "explanations"

    id: Mapped[int] = mapped_column(primary_key=True)
    prediction_id: Mapped[int] = mapped_column(ForeignKey("predictions.id"), unique=True)
    base_value_log_odds: Mapped[float]
    model_output_log_odds: Mapped[float]
    shap_consistency_check: Mapped[bool]
    content: Mapped[dict] = mapped_column(JSONB)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())

    prediction: Mapped["Prediction"] = relationship(back_populates="explanation")
    reports: Mapped[list["Report"]] = relationship(back_populates="explanation")


class Report(Base):
    __tablename__ = "reports"

    id: Mapped[int] = mapped_column(primary_key=True)
    explanation_id: Mapped[int] = mapped_column(ForeignKey("explanations.id"), index=True)
    llm_model: Mapped[str] = mapped_column(String(64))
    prompt_version: Mapped[str] = mapped_column(String(16))
    content: Mapped[dict] = mapped_column(JSONB)
    attempts: Mapped[int]
    is_faithful: Mapped[Optional[bool]]
    validation: Mapped[Optional[dict]] = mapped_column(JSONB)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())

    explanation: Mapped["Explanation"] = relationship(back_populates="reports")