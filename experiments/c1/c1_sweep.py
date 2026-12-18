"""The original arm-specific sweep with exactly one config substitution."""

import json
import os
from pathlib import Path

import cities

per_gpu = 1
runs = [dict(row, config="configs/cities_c1.yaml") for row in cities.runs]


def resumed(rows, resume):
    if len(rows) != 2 or set(resume) != {row["run_name"] for row in rows}:
        raise ValueError("Expected the original seed-1 pair")
    return [dict(row, resume_from=resume[row["run_name"]], eval_at_start=False) for row in rows]


if "C1_BLOCK" in os.environ:
    path = Path(os.environ["C1_BLOCK"]) / "manifest.json"
    runs = resumed(runs, json.loads(path.read_text())["resume"])
