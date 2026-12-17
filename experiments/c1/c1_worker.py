"""Single seed, original local sweep backend on one remote GPU."""

import json
import os
import subprocess
import sys
import time
from pathlib import Path

from cities_worker import gpu_samples


def sweep(name, root, check=False):
    cmd = [
        sys.executable,
        "-u",
        "sweep.py",
        "--backend",
        "local",
        "--name",
        name,
        "--config",
        "c1_sweep.py",
        "--no_baseline",
        "--no_wandb",
        "--no_mps",
        "--no_shuffle",
        "--per_gpu",
        "1",
        "--output_dir",
        str(root / "runs"),
    ]
    if check:
        cmd.append("--dry_run")
    subprocess.run(cmd, env=dict(os.environ, CITIES_SEEDS="1", WANDB_MODE="disabled"), check=True)


def worker(name, mode):
    if not __debug__ or mode not in ("probe", "submit", "check"):
        raise ValueError("Require enabled assertions and a recognized C1 action")
    if mode == "check":
        return sweep(name, Path("dry"), check=True)
    from c1_probe import gate, service
    from c1_report import verify

    root = Path("/output") / name
    with gpu_samples(root), service(root, "cuda") as proc:
        gate(root)
        if mode == "submit":
            start = time.monotonic()
            sweep(name, root)
            (root / "pair_seconds.json").write_text(json.dumps(time.monotonic() - start))
        if proc.poll() is not None:
            raise RuntimeError("C1 inference process exited")
    verified = verify(root, mode == "submit")
    (root / "verified.json").write_text(json.dumps(verified, indent=2, allow_nan=False))


if __name__ == "__main__":
    worker(*sys.argv[1:])
