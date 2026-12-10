from __future__ import annotations
import re
from collections import Counter


def normalize_answer(value: str) -> str:
    value = value.lower().replace(",", "")
    value = re.sub(r"\b(a|an|the)\b", " ", value)
    return " ".join(re.sub(r"[^a-z0-9.%$€£()-]", " ", value).split())


def exact_or_alias(prediction: str, answer: str, aliases: list[str] | None = None) -> float:
    predicted = normalize_answer(prediction)
    candidates = [normalize_answer(candidate) for candidate in [answer, *(aliases or [])]]
    candidates = [candidate for candidate in candidates if candidate]
    return float(bool(candidates) and any(candidate in predicted for candidate in candidates))


def token_f1(prediction: str, answer: str) -> float:
    predicted, gold = normalize_answer(prediction).split(), normalize_answer(answer).split()
    overlap = sum((Counter(predicted) & Counter(gold)).values())
    if not predicted or not gold: return float(predicted == gold)
    precision, recall = overlap / len(predicted), overlap / len(gold)
    return 2 * precision * recall / (precision + recall) if overlap else 0.0


def numeric_metrics(prediction: str, answer: str) -> dict[str, float]:
    number = re.compile(r"[-+]?[$€£]?\s*\d[\d,]*(?:\.\d+)?%?")
    def parse(value: str) -> float | None:
        match = number.search(value)
        if not match: return None
        raw = re.sub(r"[$€£,%\s]", "", match.group())
        return float(raw)
    predicted, gold = parse(prediction), parse(answer)
    currency = lambda value: next((symbol for symbol in ("$", "€", "£") if symbol in value), "")
    unit = lambda value: next((item for item in ("trillion", "billion", "million", "thousand", "%", "percent") if item in value.lower()), "")
    if predicted is None or gold is None: return {"numeric_exact": 0.0, "absolute_error": float("inf"), "relative_error": float("inf"),
                                                   "unit_correctness": 0.0, "currency_correctness": 0.0}
    error = abs(predicted - gold)
    gold_currency, gold_unit = currency(answer), unit(answer)
    return {"numeric_exact": float(error < 1e-9), "absolute_error": error, "relative_error": error / abs(gold) if gold else error,
            "unit_correctness": float(not gold_unit or unit(prediction) == gold_unit),
            "currency_correctness": float(not gold_currency or currency(prediction) == gold_currency)}
