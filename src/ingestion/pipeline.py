from __future__ import annotations

import json
from dataclasses import asdict
from pathlib import Path

from chunking import FixedTokenChunker, StructuralChunker
from common.utils import write_jsonl
from .loaders import discover_documents, load_document


def ingest_directory(raw_dir: str | Path, output_path: str | Path, *, domain: str = "finance",
                     strategy: str = "structural", max_tokens: int = 512, overlap_tokens: int = 64,
                     failures_path: str | Path | None = None) -> list:
    chunker = (StructuralChunker if strategy == "structural" else FixedTokenChunker)(max_tokens, overlap_tokens)
    chunks, failures = [], []
    for path in discover_documents(raw_dir):
        try:
            chunks.extend(chunker.chunk(load_document(path, domain)))
        except Exception as exc:
            failures.append({"path": str(path), "error": type(exc).__name__, "message": str(exc)})
    write_jsonl(output_path, (chunk.to_dict() for chunk in chunks))
    if failures_path:
        target = Path(failures_path); target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(json.dumps(failures, indent=2), encoding="utf-8")
    return chunks

