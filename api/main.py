from contextlib import asynccontextmanager
from pathlib import Path
from typing import Literal, Optional

import pandas as pd
from fastapi import Depends, FastAPI, HTTPException, Query
from groq import RateLimitError
from sqlalchemy import func, select
from sqlalchemy.orm import Session

from api.db import get_db
from api.models import Explanation, Prediction, Report, Transaction
from api.schemas import (
    ExplanationResponse,
    PredictionResponse,
    ReportResponse,
    ReportSummary,
    Stats,
    TransactionDetail,
    TransactionFeatures,
    TransactionList,
)
from src.explain import FraudExplainer
from src.report import PROMPT_VERSION, ReportGenerationError, ReportGenerator
from src.validator import validate_report

PROJECT_ROOT = Path(__file__).resolve().parent.parent
MODEL_PATH = PROJECT_ROOT / "artifacts" / "fraud_model.joblib"

RiskLevel = Literal["yüksek", "orta", "düşük"]
NOT_FOUND = {404: {"description": "İşlem bulunamadı"}}

state = {}


@asynccontextmanager
async def lifespan(app: FastAPI):
    state["explainer"] = FraudExplainer(MODEL_PATH)
    try:
        state["reporter"] = ReportGenerator()
    except Exception:
        # API anahtarı yoksa LLM raporu devre dışı kalır; API'nin geri kalanı çalışmaya devam eder
        state["reporter"] = None
    yield
    state.clear()


app = FastAPI(
    title="Fraud XAI API",
    description="XAI destekli kredi kartı dolandırıcılığı tespiti ve LLM tabanlı raporlama",
    version="0.3.0",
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


def _get_transaction_and_prediction(db: Session, trans_num: str):
    """İşlemi ve güncel model sürümüne ait tahminini getirir; yoksa 404 fırlatır."""
    row = db.execute(
        select(Transaction, Prediction)
        .join(Prediction, Prediction.trans_num == Transaction.trans_num)
        .where(Transaction.trans_num == trans_num, Prediction.model_version == _current_version())
    ).first()
    if row is None:
        raise HTTPException(status_code=404, detail="İşlem bulunamadı.")
    return row


def _get_or_create_explanation(db: Session, t: Transaction, p: Prediction):
    """Tahminin SHAP açıklamasını veritabanından getirir; yoksa üretip kaydeder."""
    if p.explanation is not None:
        return p.explanation, True

    fx = state["explainer"]
    features = {f: getattr(t, f) for f in fx.features}
    content = fx.explain(_features_frame(features), transaction_id=t.trans_num)

    explanation = Explanation(
        prediction_id=p.id,
        base_value_log_odds=content["base_value_log_odds"],
        model_output_log_odds=content["model_output_log_odds"],
        shap_consistency_check=content["shap_consistency_check"],
        content=content,
    )
    db.add(explanation)
    db.commit()
    db.refresh(explanation)
    return explanation, False


def _report_response(row: Report, trans_num: str, cached: bool) -> ReportResponse:
    return ReportResponse(
        report_id=row.id,
        trans_num=trans_num,
        cached=cached,
        llm_model=row.llm_model,
        prompt_version=row.prompt_version,
        attempts=row.attempts,
        is_faithful=row.is_faithful,
        validation=row.validation,
        created_at=row.created_at,
        report=row.content,
    )


# ---------- Model endpoint'leri (veritabanından bağımsız) ----------

@app.get("/health")
def health():
    return {
        "status": "ok",
        "model_loaded": "explainer" in state,
        "llm_available": state.get("reporter") is not None,
    }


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


# ---------- Veritabanı endpoint'leri: okuma ----------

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


@app.get("/transactions/{trans_num}", response_model=TransactionDetail, responses=NOT_FOUND)
def get_transaction(trans_num: str, db: Session = Depends(get_db)):
    t, p = _get_transaction_and_prediction(db, trans_num)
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


@app.get("/reports", response_model=list[ReportSummary])
def list_reports(limit: int = Query(20, ge=1, le=100), db: Session = Depends(get_db)):
    rows = db.execute(
        select(Report, Prediction)
        .join(Explanation, Report.explanation_id == Explanation.id)
        .join(Prediction, Explanation.prediction_id == Prediction.id)
        .order_by(Report.created_at.desc())
        .limit(limit)
    ).all()
    return [
        ReportSummary(
            report_id=r.id,
            trans_num=p.trans_num,
            risk_level=p.risk_level,
            is_faithful=r.is_faithful,
            llm_model=r.llm_model,
            prompt_version=r.prompt_version,
            created_at=r.created_at,
        )
        for r, p in rows
    ]


# ---------- Veritabanı endpoint'leri: açıklama ve rapor ----------

@app.get(
    "/transactions/{trans_num}/explanation",
    response_model=ExplanationResponse,
    responses=NOT_FOUND,
)
def get_explanation(trans_num: str, db: Session = Depends(get_db)):
    t, p = _get_transaction_and_prediction(db, trans_num)
    explanation, cached = _get_or_create_explanation(db, t, p)
    return ExplanationResponse(
        trans_num=trans_num,
        cached=cached,
        created_at=explanation.created_at,
        explanation=explanation.content,
    )


@app.post(
    "/transactions/{trans_num}/report",
    response_model=ReportResponse,
    responses={
        **NOT_FOUND,
        429: {"description": "LLM hız sınırına ulaşıldı"},
        502: {"description": "LLM geçerli bir rapor üretemedi"},
        503: {"description": "LLM servisi yapılandırılmamış"},
    },
)
def create_report(
    trans_num: str,
    force: bool = Query(False, description="true: önbellekteki raporu yok say, yenisini üret"),
    db: Session = Depends(get_db),
):
    reporter = state.get("reporter")
    if reporter is None:
        raise HTTPException(status_code=503, detail="LLM servisi yapılandırılmamış (GROQ_API_KEY eksik).")

    t, p = _get_transaction_and_prediction(db, trans_num)
    explanation, _ = _get_or_create_explanation(db, t, p)

    if not force:
        existing = db.scalar(
            select(Report)
            .where(
                Report.explanation_id == explanation.id,
                Report.llm_model == reporter.model,
                Report.prompt_version == PROMPT_VERSION,
            )
            .order_by(Report.created_at.desc())
            .limit(1)
        )
        if existing is not None:
            return _report_response(existing, trans_num, cached=True)

    try:
        report = reporter.generate(explanation.content)
    except RateLimitError:
        raise HTTPException(status_code=429, detail="LLM hız sınırına ulaşıldı. Lütfen biraz bekleyip tekrar deneyin.")
    except ReportGenerationError:
        raise HTTPException(status_code=502, detail="LLM geçerli bir rapor üretemedi. Lütfen tekrar deneyin.")

    validation = validate_report(explanation.content, report)
    row = Report(
        explanation_id=explanation.id,
        llm_model=reporter.model,
        prompt_version=PROMPT_VERSION,
        content=report.model_dump(),
        attempts=reporter.last_attempts,
        is_faithful=validation["is_faithful"],
        validation=validation,
    )
    db.add(row)
    db.commit()
    db.refresh(row)
    return _report_response(row, trans_num, cached=False)