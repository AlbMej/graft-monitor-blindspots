"""One detached, bounded GPU job. No deployment, secrets or local coordinator."""

import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import time

import modal

os.environ["GRAFT_MODAL_SECRETS"] = ""
from tools.modal_train_gr import image

app = modal.App("graft-online")
volume = modal.Volume.from_name("graft-online-results", create_if_missing=True)
LIMITS = {"probe": 420, "calibrate": 900, "smoke": 1800}


def check_prior(stage, prior, manifest):
    if stage == "probe":
        if prior is not None:
            raise ValueError("Probe takes no prior")
        return
    status = json.loads((prior / "status.json").read_text())
    result = json.loads((prior / "result.json").read_text())
    expected = {"calibrate": "probe", "smoke": "calibrate"}[stage]
    if (
        status["status"] != "complete"
        or result["stage"] != expected
        or result["device"] != "cuda"
        or result.get("reason")
        or (prior / "manifest.json").read_bytes() != manifest.read_bytes()
    ):
        raise ValueError("Expected successful GPU predecessor from this exact build")
    if stage == "smoke" and (
        result["go"] is not True or result["lock"] != json.loads((prior / "lock.json").read_text())
    ):
        raise ValueError("Calibration did not pass")


@app.function(
    image=image,
    gpu="A100-40GB",
    cpu=2,
    memory=24576,
    volumes={"/output": volume},
    timeout=1950,
    retries=0,
    max_containers=1,
)
def execute(stage: str, name: str, prior: str = ""):
    if stage not in LIMITS or not all(
        re.fullmatch("[a-z0-9][a-z0-9_-]{0,55}", x) for x in ([name, prior] if prior else [name])
    ):
        raise ValueError("Invalid job")
    base = Path("/output")
    root = base / name
    root.mkdir(exist_ok=False)
    start = time.monotonic()
    manifest = Path("/repo/manifest.json")
    info = dict(
        stage=stage,
        prior=prior,
        name=name,
        gpu="A100-40GB",
        cores=2,
        memory_mib=24576,
        status="started",
        limit=LIMITS[stage],
    )

    def save():
        info["seconds"] = time.monotonic() - start
        temp = root / "status.tmp"
        temp.write_text(json.dumps(info, indent=2))
        temp.replace(root / "status.json")
        volume.commit()
        print(info, flush=True)

    try:
        shutil.copyfile(manifest, root / "manifest.json")
        save()
        check_prior(stage, base / prior if prior else None, manifest)
        cmd = ["/build/.venv/bin/python", "-u", "worker.py", stage, str(root), "--device", "cuda"]
        if prior:
            cmd += ["--prior", str(base / prior)]
        with (root / "worker.log").open("w") as log:
            proc = subprocess.Popen(
                cmd,
                cwd="/repo",
                stdout=log,
                stderr=subprocess.STDOUT,
                env=dict(os.environ, HF_HUB_DISABLE_PROGRESS_BARS="1"),
            )
            try:
                while proc.poll() is None:
                    remaining = LIMITS[stage] - (time.monotonic() - start)
                    if remaining <= 0:
                        raise TimeoutError(stage)
                    try:
                        proc.wait(timeout=min(30, remaining))
                    except subprocess.TimeoutExpired:
                        lines = (root / "worker.log").read_text(errors="replace").splitlines()
                        info["progress"] = lines[-1][:180] if lines else "loading"
                        save()
            finally:
                if proc.poll() is None:
                    proc.kill()
                    proc.wait()
        if proc.returncode or not (root / "result.json").is_file():
            raise RuntimeError(f"worker exit {proc.returncode}, see worker.log")
        info.update(status="complete")
    except Exception as exc:
        info.update(status="failed", error=str(exc))
        raise
    finally:
        save()
