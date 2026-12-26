import re

FORBIDDEN_PATTERNS = {
    "kesin_yargi": [r"dolandırıcılıktır", r"kesinlikle dolandırıcılık", r"dolandırıcılık olduğu kesin"],
    "nedensellik": [r"yüzünden", r"neden ol(du|muş|maktadır)", r"sebep ol(du|muş|maktadır)"],
    "nitelendirme": [r"yüksek tutar", r"düşük tutar", r"kısa süre", r"uzun süre", r"erken saat", r"geç saat"],
}

NUMBER_PATTERN = r"\d+(?:[.,]\d+)*"


def _parse_number(token):
    """'1.129,96', '1129.96' ve '99,71' gibi yazımları sayıya çevirir."""
    if "," in token and "." in token:
        token = token.replace(".", "").replace(",", ".")
    elif "," in token:
        token = token.replace(",", ".")
    try:
        return float(token)
    except ValueError:
        return None


def _collect_numbers(obj, found):
    """JSON içindeki tüm sayıları (metin alanlarındakiler dahil) toplar."""
    if isinstance(obj, bool):
        return
    if isinstance(obj, (int, float)):
        found.add(abs(float(obj)))
    elif isinstance(obj, str):
        for tok in re.findall(NUMBER_PATTERN, obj):
            n = _parse_number(tok)
            if n is not None:
                found.add(n)
    elif isinstance(obj, dict):
        for v in obj.values():
            _collect_numbers(v, found)
    elif isinstance(obj, list):
        for v in obj:
            _collect_numbers(v, found)


def _is_supported(number, allowed):
    return any(abs(number - a) <= max(0.05, 0.005 * a) for a in allowed)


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
    proba_pct = explanation["fraud_probability"] * 100
    risk_text = report.risk_assessment.lower()
    pct_values = [_parse_number(t) for t in re.findall(r"%\s*(" + NUMBER_PATTERN + ")", risk_text)]
    pct_values += [_parse_number(t) for t in re.findall("(" + NUMBER_PATTERN + r")\s*%", risk_text)]
    probability_ok = any(v is not None and abs(v - proba_pct) <= 0.05 for v in pct_values)
    risk_level_ok = explanation["risk_level"] in risk_text

    # 5. Sayısal doğruluk
    text = _report_text(report)
    if explanation.get("transaction_id"):
        text = text.replace(explanation["transaction_id"], "")
    allowed = set()
    _collect_numbers(explanation, allowed)
    allowed.update({round(proba_pct, 4), explanation["decision_threshold"] * 100})
    numbers = [n for n in (_parse_number(t) for t in re.findall(NUMBER_PATTERN, text)) if n is not None]
    unsupported = sorted({n for n in numbers if not _is_supported(n, allowed)})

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