from __future__ import annotations
from common.models import Answer, RetrievedChunk
from generation.citation_parser import validate_citations


def citation_metrics(answer: Answer, evidence: list[RetrievedChunk]) -> dict[str, float]:
    errors = validate_citations(answer, evidence)
    count = len(answer.citations)
    invalid = len({e for e in errors if "Citation C" in e or "Unknown" in e})
    return {"citation_validity": float(not errors), "invalid_citation_rate": invalid / max(1, count),
            "missing_citation_rate": float(not answer.abstained and not count),
            "citation_metadata_accuracy": max(0.0, 1 - invalid / max(1, count))}

