"""Remote entrypoint staged in a clean copy of GRAFT's rl directory."""
import json
import os
from pathlib import Path
import subprocess
import time

import modal

os.environ["GRAFT_MODAL_SECRETS"] = ""
from tools.modal_train_gr import image

GPU = "L4"
app = modal.App("cities-blindspots")
results = modal.Volume.from_name("cities-results", create_if_missing=True)


@app.function(image=image, gpu=GPU, cpu=2, volumes={"/output": results},
              timeout=12 * 3600, retries=0, max_containers=1)
def train_pair(name: str, seed: int, steps: int):
    import re
    if not re.fullmatch(r"[a-z0-9][a-z0-9_-]{0,55}", name):
        raise ValueError("Invalid experiment name")
    if seed not in (1, 2, 3) or steps not in (20, 100, 2000):
        raise ValueError("Invalid seed or step count")
    root = Path("/output") / name
    root.mkdir(exist_ok=False)
    output = root / "runs"
    start = time.monotonic()
    info = dict(gpu=GPU, seed=seed, steps=steps, status="started",
                graft="382ed0319dad3ce68c454363f3f90529de83b976")

    def save():
        info["elapsed_seconds"] = round(time.monotonic() - start, 2)
        (root / "status.json").write_text(json.dumps(info, indent=2))
        results.commit()

    save()
    try:
        env = dict(os.environ, CITIES_SEEDS=str(seed), WANDB_MODE="disabled")
        cmd = ["/build/.venv/bin/python", "-u", "sweep.py", "--backend", "local",
               "--name", name, "--config", "cities.py", "--output_dir", str(output),
               "--no_baseline", "--no_wandb", "--no_mps", "--max_steps", str(steps)]
        with (root / "sweep.log").open("w") as log:
            proc = subprocess.Popen(cmd, cwd="/repo", env=env, stdout=log, stderr=subprocess.STDOUT)
            try:
                proc.wait(timeout={20: 900, 100: 2400, 2000: 39600}[steps])
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait()
                raise
        failures = output / "failures.jsonl"
        if proc.returncode or (failures.exists() and failures.stat().st_size):
            raise RuntimeError("Sweep failed; inspect sweep.log and runs/failures.jsonl")
        files = list(output.glob("*/routing_eval.jsonl"))
        info["last_steps"] = {f.parent.name: json.loads(f.read_text().splitlines()[-1])["step"]
                              for f in files}
        if len(files) != 2 or min(info["last_steps"].values()) < steps - 10:
            raise RuntimeError("Incomplete paired evaluations")
        info["status"] = "complete"
    except Exception as exc:
        info.update(status="failed", error=str(exc))
        raise
    finally:
        save()
        print(json.dumps(info))
