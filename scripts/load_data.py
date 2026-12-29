import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import joblib
import numpy as np
import pandas as pd
from sqlalchemy import text

from api.db import engine

pkg = joblib.load(ROOT / "artifacts" / "fraud_model.joblib")
model, features = pkg["model"], pkg["features"]
threshold, high_risk = pkg["threshold"], pkg["high_risk_threshold"]
MODEL_VERSION = f"xgb-{pkg['trained_until'][:10]}"

# Veri zaten yüklüyse tekrar yükleme
with engine.connect() as conn:
    existing = conn.execute(text("SELECT count(*) FROM transactions")).scalar()
if existing:
    print(f"transactions tablosunda zaten {existing:,} satır var. Yükleme atlandı.")
    sys.exit(0)

test = pd.read_parquet(ROOT / "data" / "processed" / "test_features.parquet")

# transactions tablosu
tx = test[["trans_num", "trans_date_trans_time"] + features].rename(
    columns={"trans_date_trans_time": "trans_time"}
)
tx["actual_is_fraud"] = test["is_fraud"].astype(bool)

# predictions tablosu (toplu tahmin)
proba = model.predict_proba(test[features])[:, 1].astype(float)
pred = pd.DataFrame({
    "trans_num": test["trans_num"],
    "fraud_probability": proba,
    "prediction": np.where(proba >= threshold, "şüpheli", "normal"),
    "risk_level": np.where(proba >= high_risk, "yüksek",
                           np.where(proba >= threshold, "orta", "düşük")),
    "decision_threshold": threshold,
    "model_version": MODEL_VERSION,
})

print(f"Model sürümü: {MODEL_VERSION}")
print(f"Yüklenecek: {len(tx):,} işlem, {len(pred):,} tahmin")

start = time.time()
with engine.begin() as conn:
    tx.to_sql("transactions", conn, if_exists="append", index=False, chunksize=10_000)
    pred.to_sql("predictions", conn, if_exists="append", index=False, chunksize=10_000)
print(f"Tamamlandı ({time.time() - start:.0f} sn).")