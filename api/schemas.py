from datetime import datetime
from typing import Literal, Optional

from pydantic import BaseModel, Field

from src.report import AnalystReport

Category = Literal[
    "entertainment", "food_dining", "gas_transport", "grocery_net", "grocery_pos",
    "health_fitness", "home", "kids_pets", "misc_net", "misc_pos",
    "personal_care", "shopping_net", "shopping_pos", "travel",
]


class TransactionFeatures(BaseModel):
    amt: float = Field(gt=0, description="İşlem tutarı ($)")
    category: Category = Field(description="Harcama kategorisi")
    hour: int = Field(ge=0, le=23, description="İşlem saati")
    day_of_week: int = Field(ge=0, le=6, description="Haftanın günü (0 = Pazartesi)")
    age: float = Field(ge=0, le=120, description="Kart sahibinin yaşı")
    distance_km: float = Field(ge=0, description="Müşteri–satıcı mesafesi (km)")
    hours_since_last_txn: Optional[float] = Field(default=None, ge=0,
        description="Önceki işlemden bu yana geçen süre (saat). İlk işlemde boş.")
    txn_count_24h: int = Field(ge=0, description="Önceki 24 saatteki işlem sayısı")
    amt_ratio_to_mean: Optional[float] = Field(default=None, gt=0,
        description="Tutarın müşterinin geçmiş ortalamasına oranı. İlk işlemde boş.")
    amt_sum_24h: float = Field(ge=0, description="Önceki 24 saatteki toplam harcama ($)")

    model_config = {
        "json_schema_extra": {
            "examples": [{
                "amt": 1129.96, "category": "shopping_net", "hour": 2, "day_of_week": 5,
                "age": 28.89, "distance_km": 75.0, "hours_since_last_txn": 1.506,
                "txn_count_24h": 3, "amt_ratio_to_mean": 14.255, "amt_sum_24h": 814.46,
            }]
        }
    }


class PredictionResponse(BaseModel):
    fraud_probability: float
    prediction: Literal["şüpheli", "normal"]
    risk_level: Literal["yüksek", "orta", "düşük"]
    decision_threshold: float

class TransactionSummary(BaseModel):
    trans_num: str
    trans_time: datetime
    amt: float
    category: str
    fraud_probability: float
    prediction: str
    risk_level: str
    actual_is_fraud: Optional[bool] = None


class TransactionList(BaseModel):
    total: int
    page: int
    page_size: int
    items: list[TransactionSummary]


class TransactionDetail(TransactionSummary):
    hour: int
    day_of_week: int
    age: float
    distance_km: float
    hours_since_last_txn: Optional[float]
    txn_count_24h: int
    amt_ratio_to_mean: Optional[float]
    amt_sum_24h: float
    decision_threshold: float
    model_version: str


class Stats(BaseModel):
    total_transactions: int
    by_risk_level: dict[str, int]
    suspicious_count: int
    suspicious_rate: float
    actual_fraud_count: int
    model_version: str

class ExplanationResponse(BaseModel):
    trans_num: str
    cached: bool
    created_at: datetime
    explanation: dict


class ReportResponse(BaseModel):
    report_id: int
    trans_num: str
    cached: bool
    llm_model: str
    prompt_version: str
    attempts: int
    is_faithful: Optional[bool]
    validation: Optional[dict]
    created_at: datetime
    report: AnalystReport


class ReportSummary(BaseModel):
    report_id: int
    trans_num: str
    risk_level: str
    is_faithful: Optional[bool]
    llm_model: str
    prompt_version: str
    created_at: datetime