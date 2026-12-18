"""Detached Cities C1. All gating, training, validation and persistence run remotely."""

import hashlib
import json
import os
import re
import signal
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import modal
from c1_plan import CONTINUE, STEPS, WORKER_LIMIT
from c1_budget import live_limit

os.environ["GRAFT_MODAL_SECRETS"] = ""
from tools.modal_train_gr import image

app = modal.App("cities-c1")
results = modal.Volume.from_name("cities-c1-results", create_if_missing=True)
RESOURCES = dict(gpu="A100-40GB", cpu=2, memory=24576)
if CONTINUE:
    RESOURCES.update(cpu=(2, 4), memory=(24576, 32768))


def progress(root):
    steps = {}
    for log in root.glob("runs/*/c1_train.jsonl"):
        # Count only complete, pre-update rollout records.
        rows = log.read_bytes().split(b"\n")[:-1]
        if rows:
            steps[log.parent.name] = json.loads(rows[-1])["step"] + 1
    return steps


def prepare(source, work, cities):
    manifest = json.loads((source / "manifest.json").read_text())
    if (
        manifest["working_changes"]
        or hashlib.sha256(cities).hexdigest() != manifest["cities_sha256"]
    ):
        raise ValueError("Uncommitted sources or mismatched data")
    if (manifest["stop_steps"], manifest["worker_limit"]) != (STEPS, WORKER_LIMIT):
        raise ValueError("Staged plan mismatch")
    if ("parent" in manifest) != CONTINUE:
        raise ValueError("Staged continuation mismatch")
    for rel, digest in manifest["files"].items():
        blob = (source / rel).read_bytes()
        if hashlib.sha256(blob).hexdigest() != digest:
            raise ValueError("Source mismatch " + rel)
        (work / rel).parent.mkdir(parents=True, exist_ok=True)
        (work / rel).write_bytes(blob)
    (work / "data").mkdir()
    (work / "data/cities.jsonl").write_bytes(cities)


@app.function(
    image=image,
    volumes={"/output": results},
    timeout=WORKER_LIMIT + 120,
    retries=0,
    max_containers=1,
    **(dict(startup_timeout=120, scaledown_window=10) if CONTINUE else {}),
    **RESOURCES,
)
def pilot(name: str, cities: bytes, probe_only: bool):
    if (probe_only and CONTINUE) or not re.fullmatch(r"[a-z0-9][a-z0-9_-]{0,55}", name):
        raise ValueError("Bad pilot ID")
    start = time.monotonic()
    root = Path("/output") / name
    root.mkdir(exist_ok=False)
    limit = 480 if probe_only else WORKER_LIMIT
    info = dict(
        **RESOURCES,
        status="starting",
        seed=1,
        steps=0 if probe_only else STEPS,
        scheduler_steps=2000,
        worker_limit=limit,
        name=name,
    )

    def save():
        elapsed = time.monotonic() - start
        current = root
        if CONTINUE:
            info["budget_seconds_left"] = max(0, int(limit - elapsed))
            info["matched_step"] = json.loads((root / "manifest.json").read_text())["parent"][
                "step"
            ]
            if (root / "paired.json").exists():
                info["matched_step"] = json.loads((root / "paired.json").read_text())["step"]
            if (root / "active.json").exists():
                info["block"] = json.loads((root / "active.json").read_text())
                current = root / "blocks" / str(info["block"]["stop"])
            if (root / "verified.json").exists():
                info.update(json.loads((root / "verified.json").read_text()))
        steps = progress(current)
        done = sum(steps.values())
        info.update(
            seconds=round(elapsed, 2),
            rollouts=steps,
            gate=(root / "gate.json").exists(),
            eta_seconds=round(elapsed * (2 * STEPS - done) / done) if done else None,
        )
        if CONTINUE:
            info["eta_seconds"] = None
            if "block" in info:
                tick = info["block"]
                remaining = 2 * (tick["stop"] - tick["start"]) - sum(
                    n - tick["start"] for n in steps.values()
                )
                info["block_eta_seconds"] = max(0, remaining * 10)
        (root / "status.tmp").write_text(json.dumps(info, indent=2))
        (root / "status.tmp").replace(root / "status.json")
        results.commit()
        print(json.dumps(info), flush=True)

    try:
        src = Path("/repo")
        (root / "manifest.json").write_bytes((src / "manifest.json").read_bytes())
        save()
        with tempfile.TemporaryDirectory() as tmp, (root / "sweep.log").open("w") as log:
            prepare(src, Path(tmp), cities)
            cmd = [
                "/build/.venv/bin/python",
                "-u",
                "c1_worker.py",
                name,
                "continue" if CONTINUE else "probe" if probe_only else "submit",
            ]
            proc = subprocess.Popen(
                cmd,
                cwd=tmp,
                env=dict(
                    os.environ,
                    PYTHONPATH=tmp,
                    WANDB_MODE="disabled",
                    C1_DEADLINE=str(start + limit),
                ),
                stdout=log,
                stderr=subprocess.STDOUT,
                start_new_session=True,
            )
            try:
                while proc.poll() is None:
                    remaining = limit - (time.monotonic() - start)
                    if remaining <= 0:
                        raise TimeoutError("Pilot time limit")
                    try:
                        proc.wait(timeout=min(remaining, 30))
                    except subprocess.TimeoutExpired:
                        info["status"] = (
                            ("smoke" if STEPS == 20 else "training")
                            if (root / "gate.json").exists()
                            else "probe"
                        )
                        save()
                        if CONTINUE:
                            Path(tmp, f"committed-{info['matched_step']}").touch()
                            if "block" in info:
                                failures = (
                                    root
                                    / "blocks"
                                    / str(info["block"]["stop"])
                                    / "runs/failures.jsonl"
                                )
                                if failures.exists() and failures.stat().st_size:
                                    raise RuntimeError("Continuation arm failed")
                if proc.returncode or not (root / "verified.json").exists():
                    raise RuntimeError(
                        f"Worker exited {proc.returncode}. Inspect sweep.log and runs/"
                    )
            finally:
                if proc.poll() is None:
                    os.killpg(proc.pid, signal.SIGKILL)
                    proc.wait()
        info["status"] = "complete"
    except BaseException as exc:
        info.update(status="failed", error=str(exc))
        raise
    finally:
        save()
    return info


@app.local_entrypoint()
def submit(name: str, probe_only: bool = False):
    # Only send the fork's Cities file as a function argument. This process
    # need not stay attached once Modal accepts the one remote call.
    cities = Path(__file__).resolve().parent.parent.joinpath("cities.jsonl").read_bytes()
    if CONTINUE and (probe_only or live_limit(Path(sys.executable).parent) < WORKER_LIMIT):
        raise ValueError("Invalid continuation or reduced budget since staging. No GPU call sent.")
    print(
        "C1 seed 1, maximum cumulative updates per arm"
        if CONTINUE
        else "C1 seed 1, updates per arm",
        0 if probe_only else STEPS,
        "worker limit (seconds)",
        480 if probe_only else WORKER_LIMIT,
        flush=True,
    )
    call = pilot.spawn(name, cities, probe_only)
    print("Detached Cities C1", name, call.object_id, flush=True)
    print(call.get())
