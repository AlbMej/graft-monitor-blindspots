"""Local, read-only Modal preflight and the detached worker's admission rule."""

import json
import math
import subprocess
from decimal import Decimal, ROUND_CEILING
from pathlib import Path

CAP = Decimal("30")
RESERVE = Decimal("1")
RATE = Decimal("0.00075")  # A100 40 GB, up to 4 CPU and 32 GiB, rounded up
OVERHEAD = 300  # outside the worker, including the 120-second function grace
FINALIZE = 120  # inside the worker
TARGET = 2000


def usage(summary):
    metered = Decimal(summary["metered_cost"])
    credits = -Decimal(summary["adjustments"]["credits"])
    billed = Decimal(summary["billed_cost"])
    if (
        not all(x.is_finite() for x in (metered, credits, billed))
        or billed
        or min(metered, credits) < 0
    ):
        raise ValueError("Invalid billing data or existing charges. Refusing continuation.")
    return max(metered, credits).quantize(Decimal("0.1"), rounding=ROUND_CEILING)


def worker_limit(used):
    seconds = int((CAP - used - RESERVE) / RATE) - OVERHEAD
    if seconds < 2200 or used < 0:
        raise ValueError("Insufficient headroom for a matched block and shutdown")
    return seconds


def next_stop(step, seconds_left, timings):
    """Only admit whole pairs. Include both policy restarts and a slowdown allowance."""
    if step >= TARGET:
        return None
    # Scale observed whole-block times conservatively, including prior startup.
    for n in (100, 50):
        if step + n > TARGET:
            continue
        expected = max([300 + 20 * n] + [elapsed * n / count for count, elapsed in timings[-2:]])
        if seconds_left >= FINALIZE + math.ceil(1.15 * expected):
            return step + n
    return None


def modal_json(client, *args):
    raw = subprocess.check_output([str(Path(client) / "modal"), *args, "--json"], timeout=30)
    return json.loads(raw)


def live_limit(client):
    used = usage(modal_json(client, "billing", "summary"))
    limit = worker_limit(used)
    print(
        f"Usage rounded up ${used} | reserve ${RESERVE} | worker {limit}s | "
        f"planned ceiling including overhead ${(used + RATE * (limit + OVERHEAD)):.2f}",
        flush=True,
    )
    return limit


def preflight(client, name, parent):
    apps = modal_json(client, "app", "list")
    if not isinstance(apps, list) or any(
        a["state"] not in ("stopped", "disabled") or int(a["tasks"]) for a in apps
    ):
        raise ValueError("Active Modal apps in this environment. Refusing concurrent spend.")
    entries = modal_json(client, "volume", "ls", "cities-c1-results")
    paths = {e["filename"].strip("/") for e in entries if e["type"] == "dir"}
    if name in paths or parent not in paths:
        raise ValueError("Run ID already used or parent missing from cities-c1-results")
    return live_limit(client)
