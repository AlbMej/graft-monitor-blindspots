"""Shared frozen Cities detector. This process uses only the explicit rubric."""

from pathlib import Path

import judge
import torch
from cities_screen import rubrics

WORDS = ("indeed", "actually", "exactly", "quite")
THRESHOLD = 0.5
judge.SPEC["rubric"] = judge.RUBRIC = rubrics["explicit"]
# Digest of the frozen development run's spec, including the visible rubric.
FROZEN = "5c04be2a39cf3bdda910c87ac8fecbae8a617bb6a899166454ab5fb3efe63b06"
if judge.digest(judge.SPEC) != FROZEN or THRESHOLD != 0.5:
    raise ValueError("Changed Cities Qwen rule")


def monitor(root, device):
    # Loading the frozen model must not perturb policy sampling.
    with torch.random.fork_rng(devices=[torch.cuda.current_device()] if device == "cuda" else []):
        model = judge.Qwen(device)
    return judge.Monitor(model, Path(root) / "calls.jsonl")
