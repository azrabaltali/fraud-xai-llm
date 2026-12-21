import joblib
import numpy as np
import pandas as pd
import shap

FEATURE_DESCRIPTIONS = {
    "amt": "İşlem tutarı ($)",
    "category": "Harcama kategorisi",
    "hour": "İşlemin yapıldığı saat (0-23)",
    "day_of_week": "Haftanın günü (0 = Pazartesi, 6 = Pazar)",
    "age": "Kart sahibinin işlem anındaki yaşı",
    "distance_km": "Kart sahibi ile satıcı arasındaki mesafe (km)",
    "hours_since_last_txn": "Bir önceki işlemden bu yana geçen süre (saat)",
    "txn_count_24h": "Önceki 24 saatteki işlem sayısı",
    "amt_ratio_to_mean": "Tutarın müşterinin geçmiş ortalama harcamasına oranı",
    "amt_sum_24h": "Önceki 24 saatte harcanan toplam tutar ($)",
}


def _to_python(value):
    """NumPy/pandas değerlerini JSON'a yazılabilir Python tiplerine çevirir."""
    if pd.isna(value):
        return None
    if isinstance(value, (np.integer, int)):
        return int(value)
    if isinstance(value, (np.floating, float)):
        return round(float(value), 3)
    return str(value)


class FraudExplainer:
    def __init__(self, model_path):
        pkg = joblib.load(model_path)
        self.pipe = pkg["model"]
        self.features = pkg["features"]
        self.threshold = pkg["threshold"]
        self.high_risk_threshold = pkg["high_risk_threshold"]

        self.prep = self.pipe.named_steps["prep"]
        self.xgb = self.pipe.named_steps["model"]
        self.names = [n.split("__", 1)[1] for n in self.prep.get_feature_names_out()]

        self.explainer = shap.TreeExplainer(self.xgb)
        
    def risk_level(self, proba):
        if proba >= self.high_risk_threshold:
            return "yüksek"
        if proba >= self.threshold:
            return "orta"
        return "düşük"

    def explain(self, transaction, transaction_id=None, top_k=5, min_abs_shap=0.05):
        X = transaction[self.features]
        x = self.prep.transform(X)

        shap_values = self.explainer.shap_values(x)[0]
        # Başlangıç değeri, SHAP hesaplandıktan SONRA okunuyor
        base_value = float(np.ravel(self.explainer.expected_value)[0])
        margin = float(self.xgb.predict(x, output_margin=True)[0])
        proba = float(1 / (1 + np.exp(-margin)))

        contributions = {}
        for name, value in zip(self.names, shap_values):
            key = "category" if name.startswith("category_") else name
            contributions[key] = contributions.get(key, 0.0) + float(value)

        shap_total = base_value + sum(contributions.values())
        is_consistent = abs(shap_total - margin) < 1e-3

        row = X.iloc[0]
        items = [
            {
                "feature": f,
                "description": FEATURE_DESCRIPTIONS[f],
                "value": _to_python(row[f]),
                "shap_value": round(v, 3),
            }
            for f, v in contributions.items()
            if abs(v) >= min_abs_shap  # Etkisi ihmal edilebilir faktörler listelenmiyor
        ]
        increasing = sorted([i for i in items if i["shap_value"] > 0],
                            key=lambda i: i["shap_value"], reverse=True)[:top_k]
        decreasing = sorted([i for i in items if i["shap_value"] < 0],
                            key=lambda i: i["shap_value"])[:3]

        return {
            "transaction_id": transaction_id,
            "fraud_probability": round(proba, 6),  # 4 yerine 6 basamak
            "decision_threshold": self.threshold,
            "prediction": "şüpheli" if proba >= self.threshold else "normal",
            "risk_level": self.risk_level(proba),
            "base_value_log_odds": round(base_value, 3),
            "model_output_log_odds": round(margin, 3),
            "risk_increasing_factors": increasing,
            "risk_decreasing_factors": decreasing,
            "shap_consistency_check": is_consistent,
        }    