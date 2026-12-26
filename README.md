# XAI Destekli Kredi Kartı Dolandırıcılığı Tespiti ve LLM Tabanlı Raporlama

**Explainable AI-Based Credit Card Fraud Detection and LLM-Powered Reporting System**

Kredi kartı işlemlerinde dolandırıcılığı makine öğrenmesiyle tespit eden, model kararlarını SHAP ile açıklayan ve bu açıklamaları LLM ile fraud analistlerinin anlayabileceği doğal dil raporlarına dönüştüren bütünleşik bir karar destek sistemi.

> Bitirme projesi — geliştirme aşamasındadır.

## Sistem mimarisi

```
İşlem verisi → Ön işleme ve feature engineering → XGBoost modeli → SHAP açıklaması
            → LLM raporu → FastAPI → PostgreSQL → Dashboard
```

**Temel ilke:** Dolandırıcılık kararını makine öğrenmesi modeli verir. LLM yalnızca modelin tahminini ve SHAP açıklamalarını doğal dile dönüştürür; karar vermez, veride olmayan bilgi üretmez.

## Veri seti

[Credit Card Transactions Fraud Detection Dataset](https://www.kaggle.com/datasets/kartik2112/fraud-detection) (Kaggle, Kartik Shenoy). Sparkov aracıyla üretilmiş **sentetik** bir veri setidir; gerçek müşteri bilgisi içermez.

| | İşlem sayısı | Fraud oranı | Dönem |
|---|---|---|---|
| Train | 1.296.675 | %0,58 | 01.2019 – 06.2020 |
| Test | 555.719 | %0,39 | 06.2020 – 12.2020 |

Veri dosyaları boyutları nedeniyle repoda yer almaz. Çalıştırmak için:
1. Veri setini Kaggle'dan indirin.
2. `fraudTrain.csv` ve `fraudTest.csv` dosyalarını `data/raw/` klasörüne koyun.

## Kurulum

```bash
git clone https://github.com/azrabaltali/fraud-xai-llm.git
cd fraud-xai-llm
python -m venv .venv
.venv\Scripts\Activate.ps1        # Windows (PowerShell)
# source .venv/bin/activate       # macOS / Linux
pip install -r requirements.txt
```

**LLM yapılandırması:** `.env.example` dosyasını `.env` adıyla kopyalayın ve [Groq](https://console.groq.com) API anahtarınızı girin. `.env` dosyası Git tarafından takip edilmez.

Notebook'lar sırayla çalıştırılmalıdır:

| Notebook | İçerik | Çıktı |
|---|---|---|
| `01_eda.ipynb` | Keşifsel veri analizi | Bulgular ve sütun kararları |
| `02_feature_engineering.ipynb` | Temizlik ve müşteri davranış özellikleri | `data/processed/*.parquet` |
| `03_modeling.ipynb` | Model eğitimi, eşik seçimi, test değerlendirmesi | `artifacts/fraud_model.joblib`, `artifacts/metrics.json` |
| `04_explainability.ipynb` | SHAP ile global ve local açıklamalar | Açıklanabilirlik analizleri |
| `05_llm_report.ipynb` | LLM tabanlı analist raporu ve prompt tasarımı | Örnek raporlar |

## Proje yapısı

```
fraud-xai-llm/
├── data/
│   ├── raw/            # Orijinal CSV dosyaları (repoda yok)
│   └── processed/      # İşlenmiş veri (repoda yok)
├── notebooks/          # Analiz, model ve açıklanabilirlik notebook'ları
├── src/
│   ├── explain.py      # SHAP açıklamasını yapılandırılmış JSON'a dönüştürür
│   └── report.py       # JSON'dan LLM ile analist raporu üretir
├── artifacts/          # Eğitilmiş model (repoda yok) ve metrikler
├── .env.example        # Ortam değişkenleri şablonu
├── requirements.txt
└── README.md
```

## Özellikler

| Grup | Özellikler |
|---|---|
| İşlem | Tutar, kategori, saat, haftanın günü |
| Müşteri | İşlem anındaki yaş |
| Davranış | Son işlemden bu yana geçen süre, son 24 saatteki işlem sayısı ve toplam tutar, tutarın müşterinin geçmiş ortalamasına oranı |
| Kontrol | Müşteri–satıcı mesafesi (EDA'da bilgi taşımadığı gösterildi; SHAP için sağlamlık kontrolü) |

Tüm davranış özellikleri **yalnızca işlemden önceki bilgilerle** hesaplanır (zamansal sızıntı önlemi). Cinsiyet, adillik gerekçesiyle modelde kullanılmaz. Müşteriyi tanımlayan sütunlar (isim, adres, şehir, posta kodu, meslek, şehir nüfusu) ezberlemeyi önlemek için çıkarılmıştır.

## Sonuçlar (test verisi)

Model: XGBoost · Karar eşiği: 0,1 (maliyet bazlı seçim)

| Metrik | Değer |
|---|---|
| Recall | 0,950 |
| Precision | 0,827 |
| F1 | 0,884 |
| PR-AUC | 0,970 |

Test döneminde 2.145 fraud işleminin 2.037'si yakalanmış, 426 yanlış alarm üretilmiştir.

Dengesiz veri nedeniyle accuracy başarı ölçütü olarak kullanılmamıştır. Karşılaştırma için: tüm işlemleri "normal" sınıflandıran bir model %99,4 accuracy elde eder, ancak hiçbir fraud işlemini yakalayamaz.

> **Not:** Yüksek performans büyük ölçüde sentetik verinin belirgin örüntülerinden kaynaklanmaktadır. Gerçek verilerde daha düşük performans beklenmelidir.

## Açıklanabilirlik ve raporlama

- **SHAP:** En etkili özellikler sırasıyla işlem tutarı, son 24 saatteki harcama toplamı, kategori ve saattir. Her açıklamada, başlangıç değeri ile SHAP katkılarının toplamının modelin çıktısına eşit olduğu otomatik olarak doğrulanır.
- **LLM raporu:** LLM'e yalnızca anonim işlem kimliği ve SHAP açıklamasını içeren yapılandırılmış JSON gönderilir; kişisel bilgi aktarılmaz. Rapor, Pydantic şemasıyla doğrulanır. Etki büyüklüğü ve kategori etiketleri LLM'e bırakılmadan kodda hesaplanır.
- **Faithfulness değerlendirmesi:** Risk seviyesine göre tabakalı 50 işlemde LLM raporları otomatik bir doğrulayıcıyla SHAP açıklamasına karşı kontrol edilmiştir. Raporların tamamı ilk denemede geçerli formatta üretilmiş; uydurulmuş özellik, yön hatası, desteklenmeyen sayı veya yasaklı ifade gözlenmemiştir. Doğrulayıcının kendisi elle inceleme ve regresyon testiyle doğrulanmıştır.

## Yol haritası

- [x] Keşifsel veri analizi
- [x] Ön işleme ve feature engineering
- [x] Model geliştirme ve eşik seçimi
- [x] SHAP ile açıklanabilirlik
- [x] LLM tabanlı analist raporu ve açıklama sadakati (faithfulness) değerlendirmesi
- [ ] FastAPI backend
- [ ] PostgreSQL entegrasyonu
- [ ] Dashboard
- [ ] Testler ve Docker

## Teknolojiler

Python · pandas · scikit-learn · XGBoost · SHAP · Groq API (gpt-oss-120b) · Pydantic · FastAPI · PostgreSQL · SQLAlchemy