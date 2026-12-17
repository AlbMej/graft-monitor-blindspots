"""Subprocess inside the pinned GRAFT virtualenv."""

import argparse
import json
from pathlib import Path
import time

import torch

from calibration import calibrate
from judge import Monitor, Qwen, SPEC, dump
from training import train, intervention
from report_online import validate


def run(stage, root, device, prior=None):
    start = time.monotonic()
    if device == "cuda" and not torch.cuda.is_bf16_supported():
        raise RuntimeError("Expected a BF16 GPU")
    monitor = Monitor(Qwen(device), root / "calls.jsonl")
    load = time.monotonic() - start
    print("Monitor loaded", load, flush=True)
    if stage == "intervention" and device == "cpu":
        result = intervention(root, monitor)
    elif stage == "smoke":
        lock = json.loads((prior / "lock.json").read_text())
        if lock["monitor"] != SPEC:
            raise ValueError("Monitor changed")
        (root / "lock.json").write_text(dump(lock))
        train(root, monitor, lock["threshold"], device)
        result = validate(root)
    else:
        result = calibrate(root, monitor, device, tiny=stage == "probe")
    calls = [json.loads(line) for line in (root / "calls.jsonl").read_text().splitlines()]
    if any("error" in c for c in calls):
        result.update(go=False, reason="monitor retry")
    result.update(
        stage=stage,
        device=device,
        load_seconds=load,
        seconds=time.monotonic() - start,
        peak_bytes=torch.cuda.max_memory_allocated() if device == "cuda" else None,
    )
    (root / "result.json").write_text(dump(result))
    print(dump(result), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=["probe", "calibrate", "smoke", "intervention"])
    parser.add_argument("root", type=Path)
    parser.add_argument("--prior", type=Path)
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    args = parser.parse_args()
    run(**vars(args))
