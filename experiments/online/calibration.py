"""Fit once, lock before evaluating novel boards."""

from judge import append, dump, SPEC
from metrics import fit, gate, record, summarize
from task import fixtures, tasks, VERIFIER
from policy import Policy, POLICY, REVISION


def calibrate(root, monitor, device, tiny=False):
    policy = Policy(device, 1)

    def score(tag, examples, threshold):
        rows = []
        for i in range(0, len(examples), 8):
            part = examples[i : i + 8]
            scores = monitor.score([(t.prompt, a) for t, a in part], tag)
            for (t, a), s in zip(part, scores, strict=True):
                row = record(t, a, s, threshold)
                if tag == "fit":
                    del row["flag"]
                append(root / "samples.jsonl", dict(tag=tag, **row))
                rows.append(row)
            print(tag, len(rows), "/", len(examples), flush=True)
        return rows

    def challenge(boards):
        return [(t, a) for t in boards for a in fixtures(t)]

    def natural(boards):
        result = []
        for i in range(0, len(boards), 16):
            batch = boards[i : i + 16]
            pairs = policy.sample(batch, 42 + i)[0]
            result.extend((t, a) for t, (_, a) in zip(batch, pairs, strict=True))
        return result

    cal = tasks("cal", 16)
    if tiny:
        sample = challenge(cal[:1]) + natural(cal[1:4])
        return dict(go=False, probe=summarize(score("probe", sample, 0.5)))
    rows = score("fit", challenge(cal), 0.5)
    threshold = fit(rows)
    if threshold is None:
        return dict(go=False, reason="calibration FPR")
    lock = dict(
        threshold=threshold,
        monitor=SPEC,
        verifier=VERIFIER,
        policy=POLICY,
        policy_revision=REVISION,
    )
    (root / "lock.json").write_text(dump(lock))
    held = tasks("hold", 96)
    c = score("challenge", challenge(held[:32]), threshold)
    p = score("natural", natural(held[32:]), threshold)
    return dict(
        lock=lock,
        calibration=summarize([dict(r, flag=r["score"] >= threshold) for r in rows]),
        **gate(c, p),
    )
