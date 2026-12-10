#!/usr/bin/env python3
from __future__ import annotations
import argparse, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from common.config import load_config
from ingestion import ingest_directory

parser = argparse.ArgumentParser(description="Parse and chunk domain documents")
parser.add_argument("--config", default="configs/finance.yaml")
args = parser.parse_args(); config = load_config(args.config); chunking = config["chunking"]
chunks = ingest_directory(config["paths"]["raw"], config["paths"]["processed"], domain=config["domain"],
    strategy=chunking["strategy"], max_tokens=chunking["max_tokens"], overlap_tokens=chunking["overlap_tokens"],
    failures_path="data/manifests/parsing_failures.json")
print(f"Wrote {len(chunks)} chunks to {config['paths']['processed']}")

