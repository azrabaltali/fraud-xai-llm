from contextlib import asynccontextmanager
from pathlib import Path
from typing import Literal, Optional

import pandas as pd
from fastapi import Depends, FastAPI, HTTPException, Query
from sqlalchemy import func, select
from sqlalchemy.orm import Session

from api.db import get_db
from api.models import Prediction, Transaction
from api.schemas import (
    PredictionResponse,
    Stats,
    TransactionDetail,
    TransactionFeatures,
    TransactionList,
)
from src.explain import FraudExplainer

PROJECT_ROOT = Path(__file__).resolve().parent.parent
MODEL_PATH = PROJECT_ROOT / "artifacts" / "fraud_model.joblib"

RiskLevel = Literal["yüksek", "orta", "düşük"]

state = {}


@asynccontextmanager
async def lifespan(app: FastAPI):
    state["explainer"] = FraudExplainer(MODEL_PATH)
    yield
    state.clear()


app = FastAPI(
    title="Fraud XAI API",
    description="XAI destekli kredi kartı dolandırıcılığı tespiti ve LLM tabanlı raporlama",
    version="0.2.0",
    lifespan=lifespan,
)


# ---------- Yardımcı fonksiyonlar ----------

def _features_frame(features: dict) -> pd.DataFrame:
    """Özellik sözlüğünü modelin beklediği tek satırlık DataFrame'e çevirir."""
    df = pd.DataFrame([features])
    for col in df.columns:
        if col != "category":
            df[col] = df[col].astype(float)  # None değerler NaN'a dönüşür
    return df


def _summary(t: Transaction, p: Prediction) -> dict:
    return {
        "trans_num": t.trans_num,
        "trans_time": t.trans_time,
        "amt": t.amt,
        "category": t.category,
        "fraud_probability": round(p.fraud_probability, 6),
        "prediction": p.prediction,
        "risk_level": p.risk_level,
        "actual_is_fraud": t.actual_is_fraud,
    }


def _current_version() -> str:
    return state["explainer"].model_version


# ---------- Model endpoint'leri (veritabanından bağımsız) ----------

@app.get("/health")
def health():
    return {"status": "ok", "model_loaded": "explainer" in state}


@app.post("/predict", response_model=PredictionResponse)
def predict(tx: TransactionFeatures):
    fx = state["explainer"]
    proba = float(fx.pipe.predict_proba(_features_frame(tx.model_dump()))[0, 1])
    return PredictionResponse(
        fraud_probability=round(proba, 6),
        prediction="şüpheli" if proba >= fx.threshold else "normal",
        risk_level=fx.risk_level(proba),
        decision_threshold=fx.threshold,
    )


@app.post("/explain")
def explain(tx: TransactionFeatures):
    return state["explainer"].explain(_features_frame(tx.model_dump()))


# ---------- Veritabanı endpoint'leri ----------

@app.get("/stats", response_model=Stats)
def stats(db: Session = Depends(get_db)):
    version = _current_version()
    total = db.scalar(select(func.count()).select_from(Transaction))

    rows = db.execute(
        select(Prediction.risk_level, func.count())
        .where(Prediction.model_version == version)
        .group_by(Prediction.risk_level)
    ).all()
    by_risk = {"yüksek": 0, "orta": 0, "düşük": 0}
    by_risk.update({level: count for level, count in rows})

    suspicious = by_risk["yüksek"] + by_risk["orta"]
    actual_fraud = db.scalar(
        select(func.count()).select_from(Transaction).where(Transaction.actual_is_fraud.is_(True))
    )

    return Stats(
        total_transactions=total,
        by_risk_level=by_risk,
        suspicious_count=suspicious,
        suspicious_rate=round(suspicious / total, 4) if total else 0.0,
        actual_fraud_count=actual_fraud,
        model_version=version,
    )


@app.get("/transactions", response_model=TransactionList)
def list_transactions(
    risk_level: Optional[RiskLevel] = None,
    page: int = Query(1, ge=1),
    page_size: int = Query(50, ge=1, le=200),
    db: Session = Depends(get_db),
):
    query = (
        select(Transaction, Prediction)
        .join(Prediction, Prediction.trans_num == Transaction.trans_num)
        .where(Prediction.model_version == _current_version())
    )
    if risk_level:
        query = query.where(Prediction.risk_level == risk_level)

    total = db.scalar(select(func.count()).select_from(query.subquery()))
    rows = db.execute(
        query.order_by(Prediction.fraud_probability.desc())
        .offset((page - 1) * page_size)
        .limit(page_size)
    ).all()

    return TransactionList(
        total=total,
        page=page,
        page_size=page_size,
        items=[_summary(t, p) for t, p in rows],
    )


@app.get(
    "/transactions/{trans_num}",
    response_model=TransactionDetail,
    responses={404: {"description": "İşlem bulunamadı"}},
)
def get_transaction(trans_num: str, db: Session = Depends(get_db)):
    row = db.execute(
        select(Transaction, Prediction)
        .join(Prediction, Prediction.trans_num == Transaction.trans_num)
        .where(Transaction.trans_num == trans_num, Prediction.model_version == _current_version())
    ).first()
    if row is None:
        raise HTTPException(status_code=404, detail="İşlem bulunamadı.")

    t, p = row
    return TransactionDetail(
        **_summary(t, p),
        hour=t.hour,
        day_of_week=t.day_of_week,
        age=t.age,
        distance_km=t.distance_km,
        hours_since_last_txn=t.hours_since_last_txn,
        txn_count_24h=t.txn_count_24h,
        amt_ratio_to_mean=t.amt_ratio_to_mean,
        amt_sum_24h=t.amt_sum_24h,
        decision_threshold=p.decision_threshold,
        model_version=p.model_version,
    )