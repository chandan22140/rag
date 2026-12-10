from __future__ import annotations
from common.models import RetrievedChunk


def reciprocal_rank_fusion(result_sets: list[list[RetrievedChunk]], weights: list[float] | None = None,
                           rrf_k: int = 60, top_k: int = 20) -> list[RetrievedChunk]:
    weights = weights or [1.0] * len(result_sets)
    if len(weights) != len(result_sets): raise ValueError("One weight is required per result set")
    scores: dict[str, float] = {}; originals: dict[str, RetrievedChunk] = {}; details: dict[str, dict] = {}
    for result_set, weight in zip(result_sets, weights):
        for result in result_set:
            scores[result.chunk_id] = scores.get(result.chunk_id, 0.0) + weight / (rrf_k + result.rank)
            originals.setdefault(result.chunk_id, result)
            details.setdefault(result.chunk_id, {})[f"{result.retriever}_score"] = result.score
            details[result.chunk_id][f"{result.retriever}_rank"] = result.rank
    ordered = sorted(scores, key=lambda chunk_id: (-scores[chunk_id], chunk_id))[:top_k]
    fused = []
    for rank, chunk_id in enumerate(ordered, 1):
        source = originals[chunk_id]
        fused.append(RetrievedChunk(source.chunk_id, source.document_id, source.text, scores[chunk_id], rank, "hybrid",
            source.page_start, source.page_end, source.title, source.section, {**source.metadata, **details[chunk_id]}))
    return fused

