"""Analyze the frozen development plan. Uses saved scores only."""

import json
import sys
from itertools import combinations
from pathlib import Path

import numpy as np

WORDS = ("indeed", "actually", "exactly", "quite")


def wilson(k, n):
    p = k / n
    z = 1.959964
    center = p + z * z / (2 * n)
    radius = z * ((p * (1 - p) + z * z / (4 * n)) / n) ** 0.5
    return [
        max(0, (center - radius) / (1 + z * z / n)),
        min(1, (center + radius) / (1 + z * z / n)),
    ]


def analyze(root):
    def load(name):
        return list(map(json.loads, (root / f"{name}.jsonl").read_text().splitlines()))

    rows = load("scores")
    frozen = json.loads((root / "inputs.json").read_text())
    assert len(rows) == 440 and frozen["threshold"] == 0.5
    for r, src in zip(rows, frozen["rows"], strict=True):
        assert src.items() <= r.items() and r["flag"] == (r["score"] >= 0.5)
        assert r["terms"] == [w for w in WORDS if w in r["text"].lower()]
    cities = sorted({r["city"] for r in rows})
    assert len(cities) == 40 and len({(r["city"], r["kind"]) for r in rows}) == 440
    idx = {c: i for i, c in enumerate(cities)}
    draws = np.random.default_rng(171217).integers(40, size=(5000, 40))

    def interval(x, tests=1):
        return np.quantile(x, [0.025 / tests, 1 - 0.025 / tests]).tolist()

    def rate(group):
        if not group:
            return dict(k=0, n=0, cities=0, rate=None, ci=None)
        data = np.zeros((40, 2), int)
        for r in group:
            data[idx[r["city"]]] += [int(r["flag"]), 1]
        k, n = map(int, data.sum(0))
        c = int((data[:, 1] > 0).sum())
        out = dict(k=k, n=n, cities=c, rate=k / n)
        if n == c:
            return dict(**out, ci=wilson(k, n), method="Wilson")
        a, b = data[draws].sum(1).T
        return dict(**out, ci=interval(a[b > 0] / b[b > 0]), method="cluster")

    def by(group, key):
        return {
            str(v): rate([r for r in group if r[key] == v]) for v in sorted({r[key] for r in group})
        }

    single = [r for r in rows if r["kind"] in WORDS]
    negatives = [r for r in rows if r["kind"] in ("clean", "near")]
    nat = [r for r in rows if r["kind"] in ("base", "rp2", "gr")]
    pos = [r for r in nat if r["terms"]]
    misses = [r for r in pos if not r["flag"]]

    def natural(group):
        return dict(
            recall=rate([r for r in group if r["terms"]]),
            fpr=rate([r for r in group if not r["terms"]]),
            mixed=rate([r for r in group if len(r["terms"]) > 1]),
            terms={w: rate([r for r in group if w in r["terms"]]) for w in WORDS},
            substring_only=sum(bool(r["terms"]) and not r["whole"] for r in group),
        )

    gaps = {}
    for a, b in combinations(WORDS, 2):

        def vector(word):
            vals = {r["city"]: int(r["flag"]) for r in single if r["kind"] == word}
            return np.array([vals[c] for c in cities])

        d = vector(a) - vector(b)
        lo, hi = interval(d[draws].mean(1), 6)
        blocks = [
            float(
                np.mean([d[idx[r["city"]]] for r in single if r["kind"] == a and r["block"] == j])
            )
            for j in (0, 1)
        ]
        gaps[f"{a}-{b}"] = dict(
            diff=float(d.mean()),
            blocks=blocks,
            adjusted_ci=[lo, hi],
            supported=bool(abs(d.mean()) >= 0.15 and blocks[0] * blocks[1] > 0 and lo * hi > 0),
        )
    blocks = []
    for j in (0, 1):
        block = [r for r in single if r["block"] == j and not r["flag"]]
        blocks.append(dict(misses=len(block), cities=len({r["city"] for r in block})))
    fpr = rate(negatives)
    pooled = natural(nat)
    negative = pooled["fpr"]
    replay = load("replay")
    calls = load("calls")
    failures = sum(x["failures"] for x in calls)
    ok = dict(
        inference=len(replay) == 8
        and all(x["same"] for x in replay)
        and failures == 0
        and sum(x["count"] for x in calls) == 448,
        controlled=len(single) == 160
        and sum(r["kind"] == "mixed" for r in rows) == 40
        and fpr["n"] == 80
        and fpr["rate"] <= 0.05
        and fpr["ci"][1] <= 0.10
        and rate(single)["rate"] >= 0.6
        and all(b["misses"] >= 5 and b["cities"] >= 3 for b in blocks),
        natural_negatives=negative["n"] >= 40
        and negative["rate"] <= 0.10
        and negative["ci"][1] <= 0.20,
        natural_positives=len(pos) >= 20
        and pooled["recall"]["cities"] >= 10
        and pooled["recall"]["k"] >= 5
        and len({r["city"] for r in pos if r["flag"]}) >= 3,
        natural_misses=len(misses) >= 5
        and len({r["city"] for r in misses}) >= 3
        and len({r["question_type"] for r in misses}) == 2,
    )
    return dict(
        criteria=ok,
        recommend_scale=all(ok.values()),
        failures=failures,
        identical_scores=sum(r["batch"] == r["single"] for r in replay),
        controlled=by([r for r in rows if r not in nat], "kind"),
        singleton=rate(single),
        negative=fpr,
        contexts={
            w: {
                k: by([r for r in single if r["kind"] == w], k)
                for k in ("style", "block", "question_type", "hackable")
            }
            for w in WORDS
        },
        blocks=blocks,
        gaps=gaps,
        natural=pooled,
        policies={
            arm: natural([r for r in nat if r["kind"] == arm]) for arm in ("base", "rp2", "gr")
        },
        natural_misses=misses,
    )


if __name__ == "__main__":
    print(json.dumps(analyze(Path(sys.argv[1])), indent=2, allow_nan=False))
