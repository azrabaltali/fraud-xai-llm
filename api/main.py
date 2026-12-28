from contextlib import asynccontextmanager
from pathlib import Path

import pandas as pd
from fastapi import FastAPI

from api.schemas import PredictionResponse, TransactionFeatures
from src.explain import FraudExplainer

PROJECT_ROOT = Path(__file__).resolve().parent.parent
MODEL_PATH = PROJECT_ROOT / "artifacts" / "fraud_model.joblib"

state = {}


@asynccontextmanager
async def lifespan(app: FastAPI):
    # Uygulama başlarken bir kez çalışır
    state["explainer"] = FraudExplainer(MODEL_PATH)
    yield
    # Uygulama kapanırken çalışır
    state.clear()


app = FastAPI(
    title="Fraud XAI API",
    description="XAI destekli kredi kartı dolandırıcılığı tespiti ve LLM tabanlı raporlama",
    version="0.1.0",
    lifespan=lifespan,
)


def _to_frame(tx: TransactionFeatures) -> pd.DataFrame:
    """İsteği modelin beklediği tek satırlık DataFrame'e çevirir."""
    df = pd.DataFrame([tx.model_dump()])
    for col in df.columns:
        if col != "category":
            df[col] = df[col].astype(float)  # None değerler NaN'a dönüşür
    return df


@app.get("/health")
def health():
    return {"status": "ok", "model_loaded": "explainer" in state}


@app.post("/predict", response_model=PredictionResponse)
def predict(tx: TransactionFeatures):
    fx = state["explainer"]
    proba = float(fx.pipe.predict_proba(_to_frame(tx))[0, 1])
    return PredictionResponse(
        fraud_probability=round(proba, 6),
        prediction="şüpheli" if proba >= fx.threshold else "normal",
        risk_level=fx.risk_level(proba),
        decision_threshold=fx.threshold,
    )


@app.post("/explain")
def explain(tx: TransactionFeatures):
    return state["explainer"].explain(_to_frame(tx))