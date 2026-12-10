#!/usr/bin/env python3
from __future__ import annotations
import argparse, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from common.config import load_config
from evaluation.report import generate_reports
from evaluation.runner import BenchmarkRunner

parser = argparse.ArgumentParser(description="Run B1-B7 under one controlled evaluation")
parser.add_argument("--config", default="configs/experiments.yaml")
parser.add_argument("--model-config", default="configs/finance.yaml")
parser.add_argument("--experiment-id", default="finance-mvp")
args = parser.parse_args()
result = BenchmarkRunner(load_config(args.config), load_config(args.model_config)).run(args.experiment_id)
paths = generate_reports(result, "reports/results")
print("Generated " + ", ".join(str(x) for x in paths))

