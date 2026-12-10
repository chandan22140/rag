from __future__ import annotations

import re
from difflib import SequenceMatcher
from common.models import Answer, RetrievedChunk

LABEL_RE = re.compile(r"\[(C\d+)\]")


def validate_citations(answer: Answer, evidence: list[RetrievedChunk], quote_threshold: float = .9) -> list[str]:
    errors: list[str] = []
    labels_in_text = set(LABEL_RE.findall(answer.answer))
    labels_in_output = {c.citation_id for c in answer.citations}
    if labels_in_text != labels_in_output:
        errors.append("Citation labels in answer and structured output differ")
    context = {f"C{i}": item for i, item in enumerate(evidence, 1)}
    for citation in answer.citations:
        item = context.get(citation.citation_id)
        if not item:
            errors.append(f"Unknown citation label {citation.citation_id}"); continue
        if (citation.chunk_id, citation.document_id) != (item.chunk_id, item.document_id):
            errors.append(f"Citation {citation.citation_id} maps to the wrong chunk")
        if (citation.page_start, citation.page_end) != (item.page_start, item.page_end):
            errors.append(f"Citation {citation.citation_id} has incorrect pages")
        quote = " ".join(citation.quoted_evidence.split())
        source = " ".join(item.text.split())
        if quote not in source and SequenceMatcher(None, quote, source).ratio() < quote_threshold:
            errors.append(f"Citation {citation.citation_id} quote is not present in its chunk")
    for label in labels_in_text:
        if label not in context: errors.append(f"Answer contains unknown label {label}")
    return errors

