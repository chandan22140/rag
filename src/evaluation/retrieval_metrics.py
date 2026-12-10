from __future__ import annotations
import math


def retrieval_metrics(ranked_ids: list[str], relevant_ids: set[str], ks: tuple[int, ...] = (1, 5, 10, 20)) -> dict[str, float]:
    metrics: dict[str, float] = {}
    for k in ks:
        found = [x for x in ranked_ids[:k] if x in relevant_ids]
        metrics[f"recall@{k}"] = len(set(found)) / max(1, len(relevant_ids))
        metrics[f"precision@{k}"] = len(found) / k
        metrics[f"hit_rate@{k}"] = float(bool(found))
        dcg = sum(1 / math.log2(i + 2) for i, x in enumerate(ranked_ids[:k]) if x in relevant_ids)
        ideal = sum(1 / math.log2(i + 2) for i in range(min(k, len(relevant_ids))))
        metrics[f"ndcg@{k}"] = dcg / ideal if ideal else 0.0
    ranks = [i for i, x in enumerate(ranked_ids, 1) if x in relevant_ids]
    metrics["mrr"] = 1 / min(ranks) if ranks else 0.0
    hits, precision_sum = 0, 0.0
    for rank, value in enumerate(ranked_ids, 1):
        if value in relevant_ids:
            hits += 1; precision_sum += hits / rank
    metrics["map"] = precision_sum / max(1, len(relevant_ids))
    return metrics


def relaxed_relevant(result: object, evidence: list[dict]) -> bool:
    return any(result.document_id == gold["document_id"] and result.page_start <= int(gold["page"]) <= result.page_end for gold in evidence)

