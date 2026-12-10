#!/usr/bin/env python3
from __future__ import annotations
import argparse, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from common.config import load_config
from common.models import chunk_from_dict
from common.utils import read_jsonl
from indexing import IndexManager

parser = argparse.ArgumentParser(description="Build versioned sparse and dense indexes")
parser.add_argument("--config", default="configs/finance.yaml")
args = parser.parse_args(); config = load_config(args.config)
manager = IndexManager([chunk_from_dict(x) for x in read_jsonl(config["paths"]["processed"])], config)
manager.save(config["paths"]["index"])
print(f"Built {manager.version} with {len(manager.chunks)} chunks at {config['paths']['index']}")

