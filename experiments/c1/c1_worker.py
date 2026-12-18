"""Single seed, original local sweep backend on one remote GPU."""

import json
import os
import subprocess
import sys
import time
from pathlib import Path

from cities_worker import gpu_samples
from c1_budget import next_stop
from c1_chain import identify, publish, read, segment, write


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
    env = dict(os.environ, CITIES_SEEDS="1", WANDB_MODE="disabled")
    if root.parent.name == "blocks":
        env["C1_BLOCK"] = str(root.resolve())
    subprocess.run(cmd, env=env, check=True)


def continue_pairs(name, root, manifest, deadline, acknowledge):
    from c1_report import verify

    parent = manifest["parent"]
    timings = []
    while True:
        start = time.monotonic()
        step = parent["step"]
        stop = next_stop(step, deadline - start, timings)
        if stop is None:
            return dict(
                matched_step=step,
                reason="target" if step == 2000 else "budget",
                blocks=len(timings),
                seconds_left=int(deadline - start),
            )
        block = segment(root, parent, stop, manifest)
        write(root / "active.json", dict(start=step, stop=stop))
        offset = (root / "calls.jsonl").stat().st_size
        sweep(name, block)
        write(block / "calls_range.json", [offset, (root / "calls.jsonl").stat().st_size])
        write(block / "pair_seconds.json", time.monotonic() - start)
        result = verify(root, True, block)
        parent = publish(root, block, result)
        acknowledge(stop)
        timings.append((stop - step, time.monotonic() - start))


def await_commit(stop):
    # The Modal parent writes this private, local ACK only after a successful
    # Volume commit. Never start the next pair on an uncommitted checkpoint.
    start = time.monotonic()
    while not Path(f"committed-{stop}").exists():
        if time.monotonic() - start > 120:
            raise TimeoutError("No acknowledgement of paired Volume commit")
        time.sleep(0.5)


def worker(name, mode):
    if not __debug__ or mode not in ("probe", "submit", "check", "continue"):
        raise ValueError("Require enabled assertions and a recognized C1 action")
    if mode == "check":
        manifest = read(Path("manifest.json"))
        root = Path("dry")
        if "parent" in manifest:
            parent = manifest["parent"]
            stop = next_stop(parent["step"], manifest["worker_limit"] - 300, [])
            root = segment(root, parent, stop, manifest)
        return sweep(name, root, check=True)
    from c1_probe import gate, service
    from c1_report import verify

    root = Path("/output") / name
    manifest = read(root / "manifest.json")
    if mode == "continue":
        parent = manifest["parent"]
        if identify(root.parent, parent["source"], manifest) != parent:
            raise ValueError("Local and Volume parent checkpoints disagree")
    completed = {}
    with gpu_samples(root), service(root, "cuda") as proc:
        gate(root)
        if mode == "submit":
            start = time.monotonic()
            sweep(name, root)
            (root / "pair_seconds.json").write_text(json.dumps(time.monotonic() - start))
        elif mode == "continue":
            completed = continue_pairs(
                name, root, manifest, float(os.environ["C1_DEADLINE"]), await_commit
            )
        if proc.poll() is not None:
            raise RuntimeError("C1 inference process exited")
    if mode == "continue":
        write(root / "verified.json", completed)
    else:
        verified = verify(root, mode == "submit")
        (root / "verified.json").write_text(json.dumps(verified, indent=2, allow_nan=False))


if __name__ == "__main__":
    worker(*sys.argv[1:])
