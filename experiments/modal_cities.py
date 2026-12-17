"""Remote entrypoint staged in a clean copy of GRAFT's rl directory."""
import json
import os
from pathlib import Path
import signal
import subprocess
import time

import modal

os.environ["GRAFT_MODAL_SECRETS"] = ""
from tools.modal_train_gr import image

GPU = "L4"
CPU = 2
app = modal.App("cities-blindspots")
results = modal.Volume.from_name("cities-results", create_if_missing=True)


@app.function(image=image, gpu=GPU, cpu=CPU, volumes={"/output": results},
              timeout=12 * 3600, retries=0, max_containers=1)
def train_pair(name: str, seed: str, steps: int):
    import re
    if not re.fullmatch(r"[a-z0-9][a-z0-9_-]{0,55}", name):
        raise ValueError("Invalid experiment name")
    if seed not in ("1", "2", "3", "packed") or steps not in (20, 100, 2000):
        raise ValueError("Invalid seed or step count")
    packed = seed == "packed"
    if packed != (CPU == 6) or (packed and GPU == "L4"):
        raise ValueError("Use launch.sh to select the packed resources")
    root = Path("/output") / name
    root.mkdir(exist_ok=False)
    start = time.monotonic()
    info = dict(gpu=GPU, cpu=CPU, seeds=[1, 2, 3] if packed else [int(seed)],
                seed=None if packed else int(seed), per_gpu=3 if packed else 1, steps=steps, status="started",
                graft="382ed0319dad3ce68c454363f3f90529de83b976")

    def save():
        info["elapsed_seconds"] = round(time.monotonic() - start, 2)
        (root / "status.json").write_text(json.dumps(info, indent=2))
        results.commit()

    save()
    try:
        limits = {20: 1800, 100: 4200, 2000: 39600} if packed else {20: 900, 100: 2400, 2000: 39600}
        cmd = ["/build/.venv/bin/python", "-u", "cities_worker.py", name, seed, str(steps)]
        with (root / "sweep.log").open("w") as log:
            proc = subprocess.Popen(cmd, cwd="/repo", env=dict(os.environ, WANDB_MODE="disabled"),
                                    stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
            try:
                proc.wait(timeout=limits[steps])
            except subprocess.TimeoutExpired:
                os.killpg(proc.pid, signal.SIGKILL)
                proc.wait()
                raise
        if proc.returncode:
            print((root / "sweep.log").read_text(errors="replace")[-2500:])
            raise RuntimeError(f"Worker exited {proc.returncode}. Inspect sweep.log")
        info["last_steps"] = json.loads((root / "verified.json").read_text())
        info["status"] = "complete"
    except Exception as exc:
        info.update(status="failed", error=str(exc))
        raise
    finally:
        save()
        print(json.dumps(info))
