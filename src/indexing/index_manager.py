from __future__ import annotations

import json
from dataclasses import asdict
from pathlib import Path
from typing import Any

from common.models import Chunk, chunk_from_dict
from common.utils import stable_id
from .dense_index import DenseIndex, HashEmbedder
from .sparse_index import SparseIndex


class IndexManager:
    FORMAT_VERSION = 1

    def __init__(self, chunks: list[Chunk], config: dict[str, Any] | None = None) -> None:
        self.chunks, self.config = chunks, config or {}
        dense = self.config.get("dense", {})
        sparse = self.config.get("sparse", {})
        self.embedder = HashEmbedder(int(dense.get("dimensions", 384)), bool(dense.get("normalize", True)))
        self.sparse = SparseIndex(chunks, k1=float(sparse.get("k1", 1.5)), b=float(sparse.get("b", .75)),
                                  title_weight=float(sparse.get("title_weight", 2)), section_weight=float(sparse.get("section_weight", 1.5)))
        self.dense = DenseIndex(chunks, self.embedder)
        self.version = stable_id(self.FORMAT_VERSION, dense.get("model", "hash-embedding-v1"),
                                 dense.get("revision", "1"), *(c.chunk_id for c in chunks))

    def save(self, directory: str | Path) -> None:
        target = Path(directory); target.mkdir(parents=True, exist_ok=True)
        (target / "index.json").write_text(json.dumps({"format_version": self.FORMAT_VERSION, "version": self.version,
            "config": self.config, "chunks": [c.to_dict() for c in self.chunks], "vectors": self.dense.vectors}, sort_keys=True), encoding="utf-8")

    @classmethod
    def load(cls, directory: str | Path) -> "IndexManager":
        value = json.loads((Path(directory) / "index.json").read_text(encoding="utf-8"))
        if value.get("format_version") != cls.FORMAT_VERSION: raise ValueError("Unsupported index format")
        manager = cls([chunk_from_dict(x) for x in value["chunks"]], value.get("config"))
        manager.dense = DenseIndex(manager.chunks, manager.embedder, value["vectors"])
        if manager.version != value["version"]: raise ValueError("Index checksum/version mismatch")
        return manager

