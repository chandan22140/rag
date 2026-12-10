#!/usr/bin/env python3
from __future__ import annotations
import argparse, json, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from evaluation.report import generate_reports

parser = argparse.ArgumentParser(description="Regenerate Markdown/CSV from raw experiment JSON")
parser.add_argument("--experiment-id", required=True)
args = parser.parse_args(); path = Path("reports/results") / f"{args.experiment_id}.json"
result = json.loads(path.read_text(encoding="utf-8")); print("Generated", *generate_reports(result, path.parent))

