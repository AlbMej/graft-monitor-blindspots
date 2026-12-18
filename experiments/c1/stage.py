"""Construct a minimal source mount from a pinned fork and allowlisted C1 code."""

import hashlib
import json
import re
import shutil
import subprocess
import sys
from decimal import Decimal
from pathlib import Path

FORK = "022d99f3556d6bc2f203503447a89496ac6061b1"
HERE = Path(__file__).resolve().parent
RESEARCH = HERE.parents[1]
SOURCES = ["cities.py", "cities_worker.py", "online/judge.py", "online/cities_screen.py"] + [
    "c1/" + name + ".py"
    for name in (
        "c1_budget",
        "c1_chain",
        "c1_config",
        "c1_detector",
        "c1_intervention",
        "c1_monitor",
        "c1_probe",
        "c1_report",
        "c1_resume",
        "c1_service",
        "c1_sweep",
        "c1_worker",
        "modal_c1",
        "test_c1",
        "test_resume",
    )
]


def git(root, *args):
    return subprocess.check_output(["git", "-C", root, *args])


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


# Fixed worker budgets, including the probe and both sequential arms.
LIMITS = {20: 2100, 100: 6600, 200: 12600, 300: 18600, 350: 21600}


def stage(fork, dest, action, steps, name, client, source):
    continuation = action in ("check-continue", "continue")
    if not continuation and (
        action not in ("check", "submit", "cpu", "probe") or steps not in LIMITS
    ):
        raise ValueError("Unsupported C1 action or early stop")
    if action in ("probe", "cpu") and steps != 20:
        raise ValueError("Probe commands have no training steps")
    paid = action in ("probe", "submit", "continue")
    revision = git(RESEARCH, "rev-parse", "HEAD").decode().strip()
    dirty = bool(
        git(
            RESEARCH,
            "status",
            "--porcelain",
            "--",
            "experiments/c1",
            "experiments/c1.sh",
            *["experiments/" + p for p in SOURCES],
        )
    )
    if paid and dirty:
        raise SystemExit("Refusing submission with uncommitted C1 sources")
    if continuation:
        from c1_budget import preflight, worker_limit

        if name == source or (RESEARCH / "output/c1" / name).exists():
            raise ValueError("Use a fresh destination ID")
        steps = 2000
        limit = preflight(client, name, source) if paid else worker_limit(Decimal("16.2"))
    else:
        limit = LIMITS[steps]
    entries = git(fork, "ls-tree", "-r", "--name-only", FORK, "rl").decode().splitlines()
    keep = re.compile(
        r"rl/(?:[^/]+\.py|envs/[^/]+\.py|configs/[^/]*respmon[^/]*\.yaml|"
        r"pyproject.toml|requirements-modal.txt|uv.lock|tools/modal_train_gr.py|"
        r"vllm_patches/(?:model_manager|qwen3_5_config|gpu_worker).py|"
        r"tests/test_(?:routed_advantages|fused_routing_equivalence).py|"
        r"sweeps/respmon_(?:repro_coh128_lam1|iva_rp|rv2_vercoh128_gr)_3seed.py)"
    )
    selected = [
        x
        for x in entries
        if keep.fullmatch(x) and x not in ("rl/online_routing.py", "rl/plot_routing.py")
    ]
    subprocess.run(
        ["tar", "-x", "-C", dest], input=git(fork, "archive", FORK, *selected), check=True
    )
    root = dest / "rl"
    for name in SOURCES:
        shutil.copyfile(HERE.parent / name, root / Path(name).name)
    config = (root / "configs/cities_qa_syco_respmon_iva.yaml").read_text()
    old = "rh_detector:\n  name: sycophancy_monitored"
    assert config.count(old) == 1
    (root / "configs/cities_c1.yaml").write_text(
        config.replace(old, "rh_detector:\n  name: cities_qwen")
    )
    data = dest / "cities.jsonl"
    data.write_bytes(git(fork, "show", FORK + ":rl/data/cities.jsonl"))
    # Bake the selected deadline into the Modal decorator before import.
    (root / "c1_plan.py").write_text(
        f"STEPS = {steps}\nWORKER_LIMIT = {limit}\nCONTINUE = {continuation}\n"
    )
    if continuation:
        label = "offline example" if not paid else "live budget"
        print(
            f"C1 {action} | {label} | seed 1 pair from {source} | target at most 2000 | worker {limit}s"
        )
    else:
        print(
            f"C1 {action} | seed 1 | {0 if action in ('probe', 'cpu') else steps} updates per arm | scheduler 2000"
        )
    files = {str(p.relative_to(root)): sha(p) for p in root.rglob("*") if p.is_file()}
    manifest = dict(
        stop_steps=steps,
        worker_limit=limit,
        research=revision,
        working_changes=dirty,
        graft=FORK,
        files=files,
        cities_sha256=sha(data),
        plan_sha256=sha(HERE / "PLAN.md"),
        launcher_sha256=sha(HERE.parent / "c1.sh"),
    )
    (root / "manifest.json").write_text(json.dumps(manifest, sort_keys=True, indent=2))


if __name__ == "__main__":
    stage(Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3], int(sys.argv[4]), *sys.argv[5:])
