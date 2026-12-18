"""Read-only checkpoint provenance and atomic publication of matched blocks."""

import hashlib
import json
import re

from c1_config import checksum

ORIGIN = "c1-s1-350-01"
ORIGINAL_SHA = "193496b48591d2de398132c946562df953db6757b18d60ee3dd7205801258bba"


def read(path):
    return json.loads(path.read_text())


def write(path, value):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(value, indent=2, sort_keys=True, allow_nan=False))
    tmp.replace(path)


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def fingerprints(block, step, names):
    files = [
        "model.safetensors",
        "optimizer.pt",
        "scheduler.pt",
        "trainer_state.json",
        "dual_lora_config.json",
    ]
    if step > 350:
        files.extend(["c1_state.json", "rng_state.pth"])
    result = {}
    for name in names:
        run = block / "runs" / name
        ckpt = run / f"checkpoint-{step}"
        state = read(ckpt / "trainer_state.json")
        if (state["global_step"], state["max_steps"]) != (step, 2000):
            raise ValueError("Wrong checkpoint step")
        result[name] = checksum({f: sha(ckpt / f) for f in files})
    return result


def locate(base, source):
    if not re.fullmatch(r"[a-z0-9][a-z0-9_-]{0,55}", source):
        raise ValueError("Invalid source ID")
    root = base / source
    if source == ORIGIN:
        status = read(root / "status.json")
        if (
            sha(root / "manifest.json") != ORIGINAL_SHA
            or status["status"] != "complete"
            or status["name"] != source
            or not status["gate"]
            or status["steps"] != 350
        ):
            raise ValueError("Invalid original run")
        return root, 350
    pointer = read(root / "paired.json")
    step = pointer["step"]
    if step % 50 or not 350 < step <= 2000:
        raise ValueError("Invalid pair marker")
    block = root / "blocks" / str(step)
    if sha(block / "verified.json") != pointer["verified_sha256"]:
        raise ValueError("Unverified pair")
    return block, step


def identify(base, source, manifest):
    block, step = locate(base, source)
    old = read(base / source / "manifest.json")
    for key in ("graft", "monitor_sha256", "cities_sha256", "effective_configs", "plan_sha256"):
        if old[key] != manifest[key]:
            raise ValueError(f"Parent mismatch {key}")
    names = sorted(n for n in old["effective_configs"] if n.endswith("_s1"))
    if len(names) != 2 or step == 2000 or old["working_changes"]:
        raise ValueError("Invalid or finished C1 source")
    hashes = fingerprints(block, step, names)
    if source == ORIGIN:
        from c1_resume import legacy_order

        orders = {n: checksum(legacy_order(block / "runs" / n)) for n in names}
    else:
        verified = read(block / "verified.json")
        if hashes != verified["checkpoints"]:
            raise ValueError("Checkpoint changed since commit")
        orders = old["parent"]["orders"]
    return dict(
        source=source,
        step=step,
        relative=str(block.relative_to(base)),
        checkpoints=hashes,
        orders=orders,
        manifest_sha256=sha(base / source / "manifest.json"),
    )


def segment(root, parent, stop, manifest):
    start = parent["step"]
    if stop - start not in (50, 100) or stop > 2000:
        raise ValueError("Invalid continuation interval")
    block = root / "blocks" / str(stop)
    block.mkdir(parents=True)
    resume = {
        n: f"/output/{parent['relative']}/runs/{n}/checkpoint-{start}" for n in parent["orders"]
    }
    write(
        block / "manifest.json",
        dict(
            start_steps=start,
            stop_steps=stop,
            resume=resume,
            orders=parent["orders"],
            effective_configs=manifest["effective_configs"],
            input_hashes=parent["checkpoints"],
        ),
    )
    return block


def publish(root, block, result):
    write(block / "verified.json", result)
    step = int(block.name)
    write(root / "paired.json", dict(step=step, verified_sha256=sha(block / "verified.json")))
    return dict(
        step=step,
        relative=str(block.relative_to(root.parent)),
        checkpoints=result["checkpoints"],
        orders=read(block / "manifest.json")["orders"],
    )
