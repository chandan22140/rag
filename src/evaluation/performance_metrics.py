from __future__ import annotations
import math
from statistics import mean, median, pstdev


def latency_summary(values_ms: list[float]) -> dict[str, float]:
    if not values_ms: return {}
    ordered = sorted(values_ms)
    def percentile(p: float) -> float: return ordered[min(len(ordered) - 1, math.ceil(p * len(ordered)) - 1)]
    total_seconds = sum(values_ms) / 1000
    return {"mean_ms": mean(values_ms), "median_ms": median(values_ms), "p90_ms": percentile(.9),
            "p95_ms": percentile(.95), "p99_ms": percentile(.99), "stddev_ms": pstdev(values_ms),
            "requests_per_second": len(values_ms) / total_seconds if total_seconds else float("inf")}

