#!/usr/bin/env python3
"""Run an explicitly named sparse/dense RRF-weight ablation."""
from __future__ import annotations
import copy, sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT / "src"))
from common.config import load_config
from evaluation.report import generate_reports
from evaluation.runner import BenchmarkRunner

experiment = load_config(ROOT / "configs/experiments.yaml"); models = load_config(ROOT / "configs/finance.yaml")
for key in ("dataset", "chunks", "index"): experiment[key] = str(ROOT / experiment[key])
experiment["configurations"] = [x for x in experiment["configurations"] if x["id"] == "B3"]
for sparse_weight in (0.0, 0.25, 0.5, 0.75, 1.0):
    config = copy.deepcopy(models); config["fusion"]["sparse_weight"] = sparse_weight; config["fusion"]["dense_weight"] = 1 - sparse_weight
    identifier = f"fusion-s{int(sparse_weight * 100):03d}-d{int((1-sparse_weight) * 100):03d}"
    result = BenchmarkRunner(experiment, config).run(identifier); generate_reports(result, ROOT / "reports/results")
    print(f"Completed {identifier}")
