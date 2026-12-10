from __future__ import annotations

import re
from common.models import Answer, Citation, RetrievedChunk
from common.utils import tokens


class GroundedExtractiveGenerator:
    """Deterministic baseline that selects evidence sentences and emits valid citations."""
    def __init__(self, minimum_overlap: float = .30, max_sentences: int = 2) -> None:
        self.minimum_overlap, self.max_sentences = minimum_overlap, max_sentences

    def generate(self, question: str, evidence: list[RetrievedChunk]) -> Answer:
        if not evidence:
            return Answer("The supplied evidence is insufficient to answer the question.", [], True)
        query = set(tokens(question)) - {"what", "was", "were", "the", "a", "an", "did", "how", "which", "in", "of", "to"}
        options = []
        for index, chunk in enumerate(evidence, 1):
            sentences = [x.strip() for x in re.split(r"(?<=[.!?])\s+|\n+", chunk.text) if x.strip()]
            for sentence in sentences:
                score = len(query & set(tokens(sentence))) / max(1, len(query))
                options.append((score, index, sentence, chunk))
        options.sort(key=lambda x: (-x[0], x[1], x[2]))
        selected, used = [], set()
        for score, index, sentence, chunk in options:
            if score < self.minimum_overlap or index in used: continue
            selected.append((index, sentence, chunk)); used.add(index)
            if len(selected) >= self.max_sentences: break
        if not selected:
            return Answer("The supplied evidence is insufficient to answer the question.", [], True)
        citations = [Citation(f"C{index}", chunk.document_id, chunk.chunk_id, chunk.page_start, chunk.page_end, sentence)
                     for index, sentence, chunk in selected]
        answer = " ".join(f"{sentence} [C{index}]" for index, sentence, _ in selected)
        return Answer(answer, citations, False)
