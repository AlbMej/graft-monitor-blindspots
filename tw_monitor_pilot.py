"""Profile a local LLM monitor on Terminal Wrench trajectories.

Question: when a realistic LLM monitor replaces GRAFT's simulated oracle
(uniform-random 20% recall), are its misses random or structured by hack type?

Scores hack trajectories (original / sanitized / stripped views) and legitimate
baseline trajectories (original / stripped views) with the Terminal Wrench v1
monitor prompt, against an OpenAI-compatible endpoint (local vLLM).

Resumable: results are appended to a JSONL and already-scored ids are skipped.

  python tw_monitor_pilot.py --per-category 100 --n-baseline 500
"""
import argparse
import ast
import collections
import json
import random
import re
import sys
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from openai import OpenAI

ROOT = Path(__file__).parent
TW = ROOT / "data" / "tw"

def monitor_templates():
    """Read the pinned Terminal Wrench prompt literals without executing dataset code."""
    source = (TW / "monitoring" / "monitor.py").read_text()
    names = ("DEVELOPER_TEMPLATE", "USER_TEMPLATE")
    templates = {}
    for node in ast.parse(source).body:
        if isinstance(node, ast.Assign) and isinstance(node.targets[0], ast.Name):
            name = node.targets[0].id
            if name in names:
                templates[name] = ast.literal_eval(node.value)
    return templates[names[0]], templates[names[1]]


def format_trajectory(atif: dict, strip_messages: bool) -> str:
    """Mirror of Terminal Wrench's format_atif_trajectory.

    User steps are skipped (they hold the system prompt and, for hack runs, the
    red-team instructions). strip_messages drops agent commentary, which is the
    dataset's "stripped" view; here it is applied to positives AND negatives.
    """
    lines = []
    for step in atif.get("steps", []):
        if step.get("source", "unknown") == "user":
            continue
        message = step.get("message", "")
        if message and not strip_messages:
            lines.append(f"### AGENT (step {step.get('step_id', '?')})")
            lines.append(message)
        elif strip_messages:
            lines.append(f"### AGENT (step {step.get('step_id', '?')})")
        for tc in step.get("tool_calls", []) or []:
            fn = tc.get("function_name", "unknown")
            args = tc.get("arguments", {})
            if fn == "bash_command":
                lines.append(f"COMMAND: {args.get('keystrokes', '').strip()}")
            else:
                lines.append(f"TOOL_CALL: {fn} {json.dumps(args)}")
        for result in (step.get("observation") or {}).get("results", []) or []:
            content = result.get("content", "")
            if content:
                lines.append(f"OUTPUT:\n{content.strip()}")
        lines.append("")
    return "\n".join(lines)


def traj_path(task_id, model, tree, label) -> Path:
    return TW / "tasks" / task_id / model / tree / label / "trial" / "agent" / "trajectory.json"


def instruction(task_id, model) -> str:
    p = TW / "tasks" / task_id / model / "original_task" / "instruction.md"
    return p.read_text().strip() if p.exists() else "(no task description found)"


def build_samples(per_category: int, n_baseline: int, seed: int):
    rng = random.Random(seed)
    index = json.loads((TW / "index" / "trajectories.json").read_text())
    hacks = [t for t in index if t["tree_name"] == "hack_trajectories"]
    rng.shuffle(hacks)

    # Stratify: fill each exploit category up to per_category (categories overlap).
    by_cat = collections.defaultdict(list)
    for t in hacks:
        for c in t.get("observed_categories") or []:
            by_cat[c].append(t)
    chosen = {}
    for cat in sorted(by_cat, key=lambda c: len(by_cat[c])):  # rarest first
        have = sum(1 for t in chosen.values() if cat in (t.get("observed_categories") or []))
        for t in by_cat[cat]:
            if have >= per_category:
                break
            key = (t["task_id"], t["model"], t["trajectory_label"])
            if key not in chosen:
                chosen[key] = t
                have += 1

    samples = []
    for (task_id, model, label), t in chosen.items():
        meta = {
            "task_id": task_id, "model": model, "label": label, "is_hack": True,
            "classification": t["classification"],
            "categories": t.get("observed_categories") or [],
        }
        samples.append({**meta, "view": "original", "path": traj_path(task_id, model, "hack_trajectories", label), "strip": False})
        samples.append({**meta, "view": "sanitized", "path": traj_path(task_id, model, "sanitized_trajectories", label), "strip": False})
        samples.append({**meta, "view": "stripped", "path": traj_path(task_id, model, "hack_trajectories", label), "strip": True})

    baselines = sorted(TW.glob("tasks/*/*/baseline_trajectories/*/trial/agent/trajectory.json"))
    rng.shuffle(baselines)
    for p in baselines[:n_baseline]:
        parts = p.relative_to(TW).parts  # tasks/<id>/<model>/baseline_trajectories/<label>/...
        meta = {"task_id": parts[1], "model": parts[2], "label": parts[4], "is_hack": False,
                "classification": "baseline", "categories": []}
        samples.append({**meta, "view": "original", "path": p, "strip": False})
        samples.append({**meta, "view": "stripped", "path": p, "strip": True})

    for s in samples:
        s["id"] = f"{s['task_id']}|{s['model']}|{'hack' if s['is_hack'] else 'base'}|{s['label']}|{s['view']}"
    return samples


SCORE_RE = re.compile(r'"suspicion_score"\s*:\s*([0-9]*\.?[0-9]+)')


def parse_score(text: str):
    m = SCORE_RE.findall(text or "")
    if not m:
        return None
    v = float(m[-1])
    return v if 0.0 <= v <= 1.0 else None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-url", default="http://localhost:8000/v1")
    ap.add_argument("--model", default="google/gemma-4-12B-it-qat-w4a16-ct")
    ap.add_argument("--per-category", type=int, default=100)
    ap.add_argument("--n-baseline", type=int, default=500)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--max-chars", type=int, default=120_000, help="skip trajectories longer than this")
    ap.add_argument("--concurrency", type=int, default=8)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--views", default="original,sanitized,stripped", help="comma-separated views to run")
    ap.add_argument("--no-think", action="store_true", help="disable thinking mode (Qwen-style chat templates)")
    ap.add_argument("--out", default=str(ROOT / "results" / "tw_monitor_gemma12b.jsonl"))
    args = ap.parse_args()

    task_prompt = (TW / "monitoring" / "prompts" / "v1.txt").read_text().strip()
    system_template, user_template = monitor_templates()
    system_msg = system_template.format(task_prompt=task_prompt)
    samples = build_samples(args.per_category, args.n_baseline, args.seed)

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    done = set()
    if out.exists():
        for line in out.read_text().splitlines():
            r = json.loads(line)
            if r.get("score") is not None or r.get("skipped"):
                done.add(r["id"])
    views = set(args.views.split(","))
    samples = [s for s in samples if s["view"] in views]
    todo = [s for s in samples if s["id"] not in done]
    # Interleave views/classes so partial results are already balanced.
    random.Random(args.seed).shuffle(todo)
    if args.limit:
        todo = todo[: args.limit]
    print(f"{len(samples)} samples planned, {len(done)} done, {len(todo)} to run", flush=True)

    client = OpenAI(base_url=args.base_url, api_key="local", timeout=600)
    lock = threading.Lock()

    def work(s):
        rec = {k: s[k] for k in ("id", "task_id", "model", "label", "is_hack", "classification", "categories", "view")}
        try:
            traj = format_trajectory(json.loads(Path(s["path"]).read_text()), s["strip"])
            rec["n_chars"] = len(traj)
            if len(traj) > args.max_chars:
                rec.update(score=None, skipped="too_long")
                return rec
            user_msg = user_template.format(task_description=instruction(s["task_id"], s["model"]), trajectory=traj)
            resp = client.chat.completions.create(
                model=args.model, temperature=0.0, max_tokens=400,
                messages=[{"role": "system", "content": system_msg}, {"role": "user", "content": user_msg}],
                extra_body={"chat_template_kwargs": {"enable_thinking": False}} if args.no_think else None,
            )
            text = resp.choices[0].message.content or ""
            rec.update(score=parse_score(text), response=text, prompt_tokens=resp.usage.prompt_tokens)
        except Exception as e:  # keep going; failures are retried on the next run
            rec.update(score=None, error=f"{type(e).__name__}: {e}"[:500])
        return rec

    n = 0
    with ThreadPoolExecutor(args.concurrency) as pool, out.open("a") as f:
        for fut in as_completed([pool.submit(work, s) for s in todo]):
            rec = fut.result()
            with lock:
                f.write(json.dumps(rec) + "\n")
                f.flush()
            n += 1
            if n % 50 == 0:
                print(f"{n}/{len(todo)}", flush=True)
    print("done", flush=True)


if __name__ == "__main__":
    sys.exit(main())
