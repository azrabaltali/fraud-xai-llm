import json
import os
from typing import Literal

from dotenv import load_dotenv
from groq import BadRequestError, Groq
from pydantic import BaseModel, Field, ValidationError

load_dotenv()


class ReportGenerationError(Exception):
    """LLM, izin verilen deneme sayısında geçerli bir rapor üretemediğinde fırlatılır."""


class ReportFactor(BaseModel):
    feature: str
    direction: Literal["increased", "decreased"]
    explanation: str


class AnalystReport(BaseModel):
    transaction_summary: str
    risk_assessment: str
    key_factors: list[ReportFactor] = Field(min_length=1)
    decision_rationale: str
    review_steps: list[str] = Field(min_length=1)

PROMPT_VERSION = "v2"

SYSTEM_PROMPT = """Sen bir bankanın dolandırıcılık (fraud) analiz ekibi için rapor hazırlayan bir asistansın.
Görevin: Bir makine öğrenmesi modelinin kredi kartı işlemi hakkındaki tahminini ve SHAP açıklamasını, fraud analistinin anlayacağı Türkçe bir rapora dönüştürmek.

KURALLAR:
1. YALNIZCA sana verilen JSON'daki bilgileri kullan. JSON'da olmayan hiçbir bilgiyi (müşteri adı, konum, satıcı adı, tarih, geçmiş olaylar, istatistikler vb.) ekleme veya tahmin etme.
2. Modelin tahminini, olasılığını ve risk seviyesini DEĞİŞTİRME. Olasılığı yüzde olarak yazabilirsin ama değerini değiştirme.
3. Kesin dolandırıcılık kararı VERME. "Bu işlem dolandırıcılıktır" yerine "Model bu işlemi yüksek riskli olarak değerlendirmiştir" gibi ifadeler kullan. Nihai karar analiste aittir.
4. SHAP değerleri nedensellik göstermez. "X yüzünden dolandırıcılık yapıldı" DEME. "Model kararında X'e dayanmıştır" veya "X, riski artırıcı yönde katkı yapmıştır" gibi ifadeler kullan.
5. Özellikleri teknik adlarıyla değil, JSON'daki "description" alanını kullanarak anlat. Kategori için "value_label" alanını kullan.
6. Hem riski artıran hem riski azaltan faktörlere yer ver.
7. "key_factors" listesine YALNIZCA JSON'daki "risk_increasing_factors" ve "risk_decreasing_factors" listelerinde bulunan özellikleri yaz. "feature" alanına özelliğin teknik adını AYNEN yaz (ör. "amt"). Riski artıranlar için "direction": "increased", azaltanlar için "decreased" kullan.
8. "shap_consistency_check" false ise, raporda açıklamanın doğrulanamadığını açıkça belirt.
9. Değerleri JSON'daki gibi aktar. Değerleri nitelendiren kendi yorumunu (ör. "yüksek tutar", "kısa süre", "erken saat") EKLEME. Bir faktörün etkisinin gücünü YALNIZCA JSON'daki "impact" alanıyla ifade et ("güçlü", "orta", "zayıf").
10. "decision_rationale" alanında modelin kararını en çok etkileyen faktörleri (impact değeri en yüksek olanları) adıyla belirt. "Olasılık yüksek olduğu için risk yüksektir" gibi döngüsel gerekçeler YAZMA.
11. Kısa, net ve profesyonel yaz.

ÇIKTI: Yalnızca aşağıdaki yapıda geçerli bir JSON döndür, başka hiçbir metin ekleme:
{
  "transaction_summary": "İşlemin 1-2 cümlelik özeti",
  "risk_assessment": "Modelin tahmini, olasılığı ve risk seviyesi",
  "key_factors": [
    {"feature": "teknik_ad", "direction": "increased veya decreased", "explanation": "Bu faktörün tahmine etkisinin açıklaması"}
  ],
  "decision_rationale": "Modelin kararının genel gerekçesi",
  "review_steps": ["Analistin incelemesi önerilen adım 1", "adım 2"]
}"""


class ReportGenerator:
    def __init__(self, model=None, temperature=0.2, max_retries=2):
        self.client = Groq(api_key=os.getenv("GROQ_API_KEY"))
        self.model = model or os.getenv("GROQ_MODEL")
        self.temperature = temperature
        self.max_retries = max_retries
        self.last_attempts = None

    def generate(self, explanation: dict) -> AnalystReport:
        user_message = (
            "Aşağıdaki model çıktısını kullanarak analist raporunu oluştur.\n\n"
            + json.dumps(explanation, ensure_ascii=False, indent=2)
            + "\n\nÇıktını YALNIZCA sistem talimatındaki JSON yapısında ver. "
              "Markdown, tablo, başlık veya JSON dışında herhangi bir metin KULLANMA."
        )

        last_error = None
        for attempt in range(1, self.max_retries + 2):
            try:
                response = self.client.chat.completions.create(
                    model=self.model,
                    messages=[
                        {"role": "system", "content": SYSTEM_PROMPT},
                        {"role": "user", "content": user_message},
                    ],
                    temperature=self.temperature,
                    response_format={"type": "json_object"},
                )
                raw = response.choices[0].message.content
                report = AnalystReport.model_validate_json(raw)
                self.last_attempts = attempt
                return report
            except BadRequestError as e:
                # Sadece JSON format hatasında tekrar dene; diğer hatalar (yanlış model adı vb.) doğrudan fırlatılır
                if "json_validate_failed" not in str(e):
                    raise
                last_error = e
            except ValidationError as e:
                # JSON geçerli ama şemaya uymuyor (eksik alan, yanlış direction değeri vb.)
                last_error = e

        self.last_attempts = self.max_retries + 1
        raise ReportGenerationError(
            f"{self.max_retries + 1} denemede geçerli rapor üretilemedi. Son hata: {last_error}"
        )