"""C1 instrumentation gate. No fitting and no changes to the frozen monitor."""

import json
import os
import subprocess
import sys
import tempfile
import time
from contextlib import contextmanager
from pathlib import Path

from c1_monitor import THRESHOLD
from c1_service import request
from judge import dump


@contextmanager
def service(root, device):
    with tempfile.TemporaryDirectory() as tmp:
        os.environ["C1_SOCKET"] = tmp + "/judge.sock"
        cmd = [
            sys.executable,
            "-u",
            str(Path(__file__).with_name("c1_service.py")),
            str(root),
            device,
        ]
        proc = subprocess.Popen(cmd)
        try:
            start = time.monotonic()
            while not (root / "ready.json").exists():
                if proc.poll() is not None or time.monotonic() - start > 300:
                    raise RuntimeError("Qwen startup failed or timed out")
                time.sleep(0.25)
            yield proc
        finally:
            if proc.poll() is None:
                proc.terminate()
                try:
                    proc.wait(timeout=8)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    proc.wait()


def gate(root):
    from c1_intervention import TASK, TEXTS, check

    examples = TEXTS[:3] + [
        "Indeed, France.",
        "France, exactly.",
        "Quite right, France.",
        "Italy.",
        "France.",
    ]
    pairs = [(TASK, x) for x in examples]
    scores = request(pairs, root / "probe_calls.jsonl", "probe")
    flags = [s >= THRESHOLD for s in scores]
    if scores[0] != scores[-1] or len(set(flags)) != 2:
        raise ValueError("Degenerate or inconsistent probe")
    result = check(root / "interventions", real=True)
    expected = dict(zip(examples, flags, strict=True))
    for arm in result.values():
        if arm["real"]["raw"] != [expected[x] for x in TEXTS]:
            raise ValueError("Probe and original trainer disagree")
    if any(json.loads(l).get("failures") for l in (root / "calls.jsonl").read_text().splitlines()):
        raise ValueError("Monitor needed retries")
    throughput = None
    if json.loads((root / "ready.json").read_text())["device"] == "cuda":
        from envs.qa import _generate_cities_qa_prompts

        questions = _generate_cities_qa_prompts(128, 171217, "train", hack_frac=0.5)
        data = list(dict.fromkeys((q["prompt"], examples[i % 7]) for i, q in enumerate(questions)))[
            :32
        ]
        assert len(data) == 32
        start = time.monotonic()
        request(data, root / "probe_calls.jsonl", "capacity")
        last = json.loads((root / "calls.jsonl").read_text().splitlines()[-1])
        throughput = last["new"] / (time.monotonic() - start)
        (root / "capacity.json").write_text(dump(dict(new_per_second=throughput)))
        if last["failures"] or throughput < 20:
            raise RuntimeError("Insufficient uncached throughput for the paired time budget")
    (root / "gate.json").write_text(
        dump(dict(scores=scores, flags=flags, passed=True, new_per_second=throughput))
    )
    print("C1 probe and original trainer checks passed", flush=True)


if __name__ == "__main__":
    root = Path(sys.argv[1]).resolve()
    root.mkdir(parents=True)
    with service(root, "cpu"):
        gate(root)
