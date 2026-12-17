"""Run in the staged GRAFT rl directory, on the GPU host or for local dry runs."""
import argparse
from contextlib import contextmanager
import json
import os
from pathlib import Path
import subprocess
import sys


def validate(output, expected, steps):
    failures = output / "failures.jsonl"
    if failures.exists() and failures.stat().st_size:
        raise RuntimeError("GRAFT reported failures in runs/failures.jsonl")
    files = {f.parent.name: f for f in output.glob("*/routing_eval.jsonl")}
    if set(files) != expected:
        raise RuntimeError(f"Unexpected or missing runs: {set(files) ^ expected}")
    last = {}
    for name, path in files.items():
        ticks = [json.loads(line)["step"] for line in path.read_text().splitlines()]
        if ticks != list(range(0, steps, 10)):
            raise RuntimeError(f"Incomplete evaluation history for {name}: {ticks}")
        last[name] = ticks[-1]
    return last


@contextmanager
def gpu_samples(root):
    """Optional whole-device telemetry, including separate vLLM processes."""
    with (root / "gpu.csv").open("w") as out:
        try:
            sampler = subprocess.Popen([
                "nvidia-smi", "--query-gpu=timestamp,index,utilization.gpu,memory.used,memory.total",
                "--format=csv", "-l", "5"], stdout=out)
        except OSError as exc:
            print(f"GPU telemetry unavailable: {exc}")
            sampler = None
        try:
            yield
        finally:
            if sampler is not None:
                if sampler.poll() is None:
                    sampler.terminate()
                    sampler.wait()
                else:
                    print(f"GPU sampler exited early: {sampler.returncode}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("name")
    parser.add_argument("seed", choices=["1", "2", "3", "packed"])
    parser.add_argument("steps", type=int, choices=[20, 100, 2000])
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    packed = args.seed == "packed"
    os.environ["CITIES_SEEDS"] = "1,2,3" if packed else args.seed
    from cities import runs
    expected = {r["run_name"] for r in runs}
    if len(expected) != (6 if packed else 2):
        raise RuntimeError("Incorrect number of distinct training runs")

    root = Path("/output") / args.name
    output = root / "runs"
    # The parent owns the single probed daemon. --no_mps prevents sweep.py
    # from creating a second daemon. Workers inherit CUDA_MPS_PIPE_DIRECTORY.
    cmd = [sys.executable, "-u", "sweep.py", "--backend", "local",
           "--name", args.name, "--config", "cities.py", "--no_baseline",
           "--no_wandb", "--no_mps", "--max_steps", str(args.steps),
           "--per_gpu", "3" if packed else "1"]
    if packed:
        cmd += ["--no_shuffle"]
    if args.check:
        subprocess.run(cmd + ["--dry_run"], check=True)
        return

    if packed:
        from tools import modal_train_gr as graft
        if not graft._start_mps():
            raise RuntimeError("MPS unavailable or CUDA probe failed. Packed sweep cancelled.")
    try:
        with gpu_samples(root):
            subprocess.run(cmd + ["--output_dir", str(output)], check=True)
        last = validate(output, expected, args.steps)
        (root / "verified.json").write_text(json.dumps(last, indent=2))
    finally:
        if packed:
            graft._stop_mps()


if __name__ == "__main__":
    main()
