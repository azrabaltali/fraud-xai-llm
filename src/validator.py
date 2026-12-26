import math
import re

FORBIDDEN_PATTERNS = {
    "kesin_yargi": [r"dolandırıcılıktır", r"kesinlikle dolandırıcılık", r"dolandırıcılık olduğu kesin"],
    "nedensellik": [r"yüzünden", r"neden ol(du|muş|maktadır)", r"sebep ol(du|muş|maktadır)"],
    "nitelendirme": [r"yüksek tutar", r"düşük tutar", r"kısa süre", r"uzun süre", r"erken saat", r"geç saat"],
}

# Sayı kalıbı: 1129.96, 1.129,96, 99,71 ve bilimsel gösterim (1.3e-05)
NUMBER_PATTERN = r"\d+(?:[.,]\d+)*(?:[eE][-+]?\d+)?"

# Sayı içermesine rağmen sayısal anlamı olmayan alanlar
NON_NUMERIC_KEYS = {"transaction_id"}


def _parse_number(token):
    """Metindeki bir sayıyı (değer, ondalık basamak sayısı) olarak döndürür.
    Bilimsel gösterimde basamak sayısı None olur. Sonsuz/tanımsız değerler reddedilir."""
    if "e" in token.lower():
        try:
            value = float(token.replace(",", "."))
        except ValueError:
            return None, None
        return (value, None) if math.isfinite(value) else (None, None)
    if "," in token and "." in token:
        token = token.replace(".", "").replace(",", ".")
    elif "," in token:
        token = token.replace(",", ".")
    try:
        value = float(token)
    except ValueError:
        return None, None
    if not math.isfinite(value):
        return None, None
    decimals = len(token.split(".")[1]) if "." in token else 0
    return value, decimals


def _collect_numbers(obj, found):
    """JSON içindeki tüm sayıları (metin alanlarındakiler dahil) toplar.
    NON_NUMERIC_KEYS içindeki alanlar atlanır."""
    if isinstance(obj, bool):
        return
    if isinstance(obj, (int, float)):
        if math.isfinite(obj):
            found.add(abs(float(obj)))
    elif isinstance(obj, str):
        for tok in re.findall(NUMBER_PATTERN, obj):
            n, _ = _parse_number(tok)
            if n is not None:
                found.add(n)
    elif isinstance(obj, dict):
        for k, v in obj.items():
            if k not in NON_NUMERIC_KEYS:
                _collect_numbers(v, found)
    elif isinstance(obj, list):
        for v in obj:
            _collect_numbers(v, found)


def _is_supported(value, decimals, allowed):
    """Sayı, JSON'daki bir değerin yuvarlanmış (veya kesilmiş) hâli mi?"""
    for a in allowed:
        if decimals is None:  # Bilimsel gösterim: %1 göreli tolerans
            if a != 0 and abs(value - a) <= 0.01 * abs(a):
                return True
        else:
            factor = 10 ** decimals
            if abs(round(a, decimals) - value) < 1e-9:
                return True
            if abs(math.floor(a * factor) / factor - value) < 1e-9:  # Kesme (99.7128 → 99.71)
                return True
    return False


def _report_text(report):
    parts = [report.transaction_summary, report.risk_assessment, report.decision_rationale]
    parts += [f.explanation for f in report.key_factors]
    parts += report.review_steps
    return " ".join(parts)


def validate_report(explanation: dict, report) -> dict:
    """LLM raporunu, üretildiği SHAP açıklamasıyla karşılaştırır."""
    expected_dir = {f["feature"]: "increased" for f in explanation["risk_increasing_factors"]}
    expected_dir.update({f["feature"]: "decreased" for f in explanation["risk_decreasing_factors"]})

    # 1-2. Özellik ve yön doğruluğu
    reported = [f.feature for f in report.key_factors]
    hallucinated = [f for f in reported if f not in expected_dir]
    direction_errors = [
        f.feature for f in report.key_factors
        if f.feature in expected_dir and f.direction != expected_dir[f.feature]
    ]
    valid = [f for f in reported if f in expected_dir]

    # 3. Kapsam
    missing = [f for f in expected_dir if f not in reported]
    coverage = 1 - len(missing) / len(expected_dir) if expected_dir else 1.0

    # 4. Olasılık ve risk seviyesi
    proba = explanation["fraud_probability"]
    proba_pct = proba * 100
    risk_text = report.risk_assessment.lower()
    pct_tokens = re.findall(r"%\s*(" + NUMBER_PATTERN + ")", risk_text)
    pct_tokens += re.findall("(" + NUMBER_PATTERN + r")\s*%", risk_text)
    probability_ok = any(
        _is_supported(*_parse_number(t), {proba_pct}) for t in pct_tokens
        if _parse_number(t)[0] is not None
    )
    risk_level_ok = explanation["risk_level"] in risk_text

    # 5. Sayısal doğruluk
    text = _report_text(report)
    if explanation.get("transaction_id"):
        text = text.replace(explanation["transaction_id"], "")
    allowed = set()
    _collect_numbers(explanation, allowed)
    allowed.update({proba_pct, explanation["decision_threshold"] * 100})
    parsed = [_parse_number(t) for t in re.findall(NUMBER_PATTERN, text)]
    unsupported = sorted({v for v, d in parsed if v is not None and not _is_supported(v, d, allowed)})

    # 6. Yasaklı ifadeler
    lower = text.lower()
    forbidden = {
        cat: [p for p in patterns if re.search(p, lower)]
        for cat, patterns in FORBIDDEN_PATTERNS.items()
    }

    is_faithful = (
        not hallucinated
        and not direction_errors
        and probability_ok
        and risk_level_ok
        and not unsupported
        and not forbidden["kesin_yargi"]
        and not forbidden["nedensellik"]
    )

    return {
        "n_reported_factors": len(reported),
        "hallucinated_features": hallucinated,
        "feature_precision": len(valid) / len(reported) if reported else 0.0,
        "direction_errors": direction_errors,
        "direction_accuracy": 1 - len(direction_errors) / len(valid) if valid else 0.0,
        "coverage": round(coverage, 3),
        "missing_factors": missing,
        "probability_ok": probability_ok,
        "risk_level_ok": risk_level_ok,
        "unsupported_numbers": unsupported,
        "forbidden_phrases": forbidden,
        "is_faithful": is_faithful,
    }