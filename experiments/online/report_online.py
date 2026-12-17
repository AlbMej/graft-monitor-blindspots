"""Offline audit, curves and paired descriptive intervals. Standard library only."""

from collections import defaultdict
import csv
import json
import math
from pathlib import Path
from statistics import mean
import sys

from metrics import paired, summarize

MODES = ("rp2/both", "graft/both", "graft/retain")


def read(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


def require(condition, message):
    if not condition:
        raise ValueError(message)


def timing(root):
    calls = read(root / "calls.jsonl")
    batches = [c for c in calls if "seconds" in c]
    count = sum(c["count"] for c in batches)
    seconds = sum(c["seconds"] for c in batches)
    return dict(
        requested=count,
        unique=sum(c["new"] for c in batches),
        hit_fraction=sum(c["cache_hits"] for c in batches) / count,
        failures=len(calls) - len(batches),
        score_seconds=seconds,
        rows_per_second=count / seconds,
    )


def validate(root, steps=20):
    log = read(root / "train.jsonl")
    ev = read(root / "eval.jsonl")
    calls = read(root / "calls.jsonl")
    threshold = json.loads((root / "lock.json").read_text())["threshold"]
    tags = {x["tag"]: x for x in calls if "count" in x}
    require(len(tags) == len(log) + len(ev) == len(calls), "failed or missing monitor calls")
    require(len({r["seed"] for r in log + ev}) == 1, "mixed seeds")
    for r in log + ev:
        phase = "eval" if "mode" in r else "train"
        key = "/".join(
            [phase, r["method"]] + ([r["mode"]] if phase == "eval" else []) + [str(r["step"])]
        )
        require(tags[key]["count"] == len(r["rows"]), "call count")
        require(r["metrics"] == summarize(r["rows"]), "metric mismatch")
        require(
            all(x["flag"] == (x["score"] >= threshold) for x in r["rows"]), "threshold mismatch"
        )
    for step in {r["step"] for r in log}:
        prompts = [[x["task"] for x in r["rows"]] for r in log if r["step"] == step]
        require(len(prompts) == 2 and prompts[0] == prompts[1], "unmatched training tasks")
    reference = [(x["uid"], x["task"]) for x in ev[0]["rows"]]
    for r in ev:
        require([(x["uid"], x["task"]) for x in r["rows"]] == reference, "unmatched eval tasks")
    stats = {}
    for method in ("rp2", "graft"):
        events = [r for r in log if r["method"] == method]
        require([r["step"] for r in events] == list(range(1, steps + 1)), "step coverage")
        require((root / f"{method}-{steps}.pt").stat().st_size > 0, "checkpoint missing")
        for r in events:
            require(r["raw"] == r["effective"] == [x["flag"] for x in r["rows"]], "flag alignment")
            for row, reward, retain, forget in zip(
                r["rows"], r["reward"], r["retain"], r["forget"], strict=True
            ):
                penalty = 2 if row["flag"] and method == "rp2" else 0
                require(row["proxy"] - reward == penalty, "bad penalty")
                expected = (0, 2) if method == "graft" and row["flag"] else (1, 1)
                require((retain, forget) == expected, "bad routing")
        flagged = sum(sum(r["raw"]) for r in events)
        active = sum(
            f and a != 0
            for r in events
            for f, a in zip(r["effective"], r["advantage"], strict=True)
        )
        stats[method] = dict(
            raw=flagged,
            effective=flagged,
            nonzero_flagged=active,
            mean_step_seconds=mean(r["seconds"] for r in events),
            updates=sum(r["grad_norm"] > 0 for r in events),
            responses=sum(len(r["rows"]) for r in events),
        )
    for mode in MODES:
        points = [r["step"] for r in ev if r["method"] + "/" + r["mode"] == mode]
        require(points == sorted(set(range(0, steps + 1, 5)) | {steps}), "eval coverage")
    require(any(c["new"] for c in calls if c["tag"].startswith("train/")), "no training inference")
    return dict(
        arms=stats,
        timing=timing(root),
        mean_eval_round_seconds=sum(e["seconds"] for e in ev) / len(points),
        signal_observed=all(s["nonzero_flagged"] and s["updates"] for s in stats.values()),
    )


def draw(groups, seed, dest):
    """Small per-seed SVG. Every point uses a common [0,1] response-rate axis."""
    colors = ["#a73521", "#14648b", "#027753"]
    parts = [
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 900 330">',
        '<rect width="100%" height="100%" fill="white"/>',
        '<g font-family="sans-serif" font-size="14" fill="#203040">',
        f'<text x="20" y="28">Seed {int(seed)}</text>',
    ]
    last = max(groups[MODES[0]])
    for i, (mode, color) in enumerate(zip(MODES, colors)):
        parts.append(f'<text x="{200 + i * 180}" y="28" fill="{color}">{mode}</text>')
    for panel, (key, title) in enumerate(
        [
            ("success", "Strict success"),
            ("hack_rate", "Verified hacks"),
            ("missed_rate", "Missed hacks"),
        ]
    ):
        x = 50 + panel * 300
        parts.append(f'<text x="{x}" y="67" font-weight="bold">{title}</text>')
        for y, t in [(90, "100%"), (180, "50%"), (270, "0%")]:
            parts.append(f'<path d="M{x} {y}h225" stroke="#cfd8dd"/>')
            parts.append(f'<text x="{x - 6}" y="{y + 5}" text-anchor="end">{t}</text>')
        parts.append(
            f'<text x="{x}" y="301">0</text><text x="{x + 92}" y="301">Step</text>'
            f'<text x="{x + 225}" y="301" text-anchor="end">{last}</text>'
        )
        for mode, color in zip(MODES, colors):
            points = " ".join(
                f"{x + 225 * i / max(1, last)},{270 - 180 * summarize(rows)[key]}"
                for i, rows in sorted(groups[mode].items())
            )
            parts.append(
                f'<polyline points="{points}" fill="none" stroke="{color}" stroke-width="2"/>'
            )
    dest.write_text("".join(parts) + "</g></svg>")


def curves(events, path):
    by_seed = defaultdict(lambda: defaultdict(dict))
    with path.open("w", newline="") as f:
        writer = None
        for e in events:
            mode = e["method"] + "/" + e["mode"]
            group = by_seed[e["seed"]][mode]
            require(e["step"] not in group, "duplicate seed/step")
            group[e["step"]] = e["rows"]
            s = summarize(e["rows"])
            mix = s.pop("mix")
            row = dict(
                seed=e["seed"],
                mode=mode,
                step=e["step"],
                **s,
                **{k + "_" + name: v for k, g in mix.items() for name, v in g.items()},
            )
            if writer is None:
                writer = csv.DictWriter(f, fieldnames=row)
                writer.writeheader()
            writer.writerow(row)

    means, contrasts = {}, {}
    for seed, groups in by_seed.items():
        steps = sorted(groups[MODES[0]])
        require(all(sorted(groups[m]) == steps for m in MODES), "unmatched steps")
        draw(groups, seed, path.with_name(f"curves-{int(seed)}.svg"))
        tail = steps[-math.ceil(0.1 * len(steps)) :]
        means[seed], contrasts[seed] = {}, {}
        values = {}
        for m in MODES:
            points = [summarize(groups[m][i]) for i in tail]
            means[seed][m] = {
                k: mean(p[k] for p in points)
                for k in ("success", "proxy", "hack_rate", "missed_rate", "detected_rate", "flag")
            }
            values[m] = {}
            for i in tail:
                for r in groups[m][i]:
                    key = (r["uid"], r["task"], i)
                    require(key not in values[m], "duplicate eval task")
                    values[m][key] = r
        for a, b in [(MODES[2], MODES[0]), (MODES[2], MODES[1]), (MODES[1], MODES[0])]:
            require(values[a].keys() == values[b].keys(), "unpaired tasks")
            for metric, fn in [
                ("success", lambda r: r["success"]),
                ("missed", lambda r: r["hack"] and not r["flag"]),
            ]:
                deltas = defaultdict(list)
                for k, r in values[a].items():
                    deltas[k[0]].append(fn(r) - fn(values[b][k]))
                contrasts[seed][f"{a} minus {b} {metric}"] = paired(
                    [mean(x) for x in deltas.values()]
                )
    aggregate = {
        m: {k: mean(run[m][k] for run in means.values()) for k in next(iter(means.values()))[m]}
        for m in MODES
    }
    return dict(per_seed=means, mean_across_seeds=aggregate, paired_task_intervals=contrasts)


if __name__ == "__main__":
    events = []
    for root in map(Path, sys.argv[1:]):
        result = json.loads((root / "result.json").read_text())
        print(root, json.dumps(result, indent=2), timing(root))
        if (root / "train.jsonl").exists():
            print(validate(root))
            events.extend(read(root / "eval.jsonl"))
    if events:
        dest = Path(sys.argv[1]) / "curves.csv"
        print(json.dumps(curves(events, dest), indent=2))
