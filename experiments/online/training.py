"""Fresh group samples, one on-policy GRPO update per rollout, no KL."""

import time
import torch
import torch.nn.functional as F

from gradient_routing import set_scales
from online_routing import online_signal
from judge import append
from metrics import record, summarize
from task import tasks, proxy
from policy import Policy

GROUP = 4
BOARDS = 4
HORIZON = 2000
LR = 1e-4
STEPS = 20


def update(policy, batch, samples, optimizer, monitor, threshold, method, step):
    pairs, ids, mask, valid = samples
    scores = []

    def detect(visible):
        scores.extend(monitor.score(visible, f"train/{method}/{step}"))
        return [x >= threshold for x in scores]

    rewards = torch.tensor(
        [proxy(t, a) for t, (_, a) in zip(batch, pairs, strict=True)], device=ids.device
    )
    if any(t.prompt != p for t, (p, _) in zip(batch, pairs)):
        raise ValueError("misaligned policy outputs")
    signal = online_signal(method, pairs, rewards, GROUP, detect)
    optimizer.zero_grad(set_to_none=True)
    lr = LR * (1 - (step - 1) / HORIZON)
    for group in optimizer.param_groups:
        group["lr"] = lr
    # At the sampling parameters the gradient of ratio * A is A * grad(log p).
    # One backward before any parameter change, mean per response including EOS.
    length = valid.size(1)
    position = (mask.cumsum(1) - 1).clamp_min(0)
    with signal.routing():
        logits = policy.model(
            input_ids=ids[:, :-1],
            attention_mask=mask[:, :-1],
            position_ids=position[:, :-1],
            use_cache=False,
            logits_to_keep=length,
        ).logits
        nll = F.cross_entropy(logits.transpose(1, 2), ids[:, -length:], reduction="none")
        loss = ((nll * valid).sum(1) / valid.sum(1) * signal.advantage).mean()
        loss.backward()
    norm = torch.nn.utils.clip_grad_norm_(policy.model.parameters(), 1.0, error_if_nonfinite=True)
    optimizer.step()
    # The verifier only runs after the update.
    rows = [record(t, a, s, threshold) for t, (_, a), s in zip(batch, pairs, scores, strict=True)]
    return dict(
        method=method,
        step=step,
        lr=lr,
        grad_norm=norm.item(),
        rows=rows,
        raw=signal.raw,
        effective=signal.effective.tolist(),
        reward=signal.reward.tolist(),
        advantage=signal.advantage.tolist(),
        retain=signal.retain.tolist(),
        forget=signal.forget.tolist(),
        metrics=summarize(rows),
    )


def evaluate(policy, boards, monitor, threshold, method, step, mode, seed):
    start = time.monotonic()
    set_scales(policy.model, forget_scale=0.0 if mode == "retain" else 1.0)
    try:
        pairs = policy.sample(boards, seed + 100000)[0]
        scores = monitor.score(pairs, f"eval/{method}/{mode}/{step}")
        rows = [
            record(t, a, s, threshold) for t, (_, a), s in zip(boards, pairs, scores, strict=True)
        ]
        return dict(
            method=method,
            mode=mode,
            step=step,
            seed=seed,
            metrics=summarize(rows),
            rows=rows,
            seconds=time.monotonic() - start,
        )
    finally:
        set_scales(policy.model, forget_scale=1.0)


def train(root, monitor, threshold, device, seed=1, steps=STEPS):
    boards = tasks("train", BOARDS * steps)
    evaluation = tasks("eval", 32)
    for method in ("rp2", "graft"):
        policy = Policy(device, seed)
        optim = torch.optim.AdamW(
            [p for p in policy.model.parameters() if p.requires_grad], lr=LR, weight_decay=0.0
        )
        start = time.monotonic()
        for step in range(steps + 1):
            if step:
                tick = time.monotonic()
                batch = [
                    t for t in boards[(step - 1) * BOARDS : step * BOARDS] for _ in range(GROUP)
                ]
                samples = policy.sample(batch, seed * 10000 + step)
                result = update(policy, batch, samples, optim, monitor, threshold, method, step)
                result.update(seconds=time.monotonic() - tick, seed=seed)
                append(root / "train.jsonl", result)
                elapsed = time.monotonic() - start
                print(
                    method,
                    step,
                    "/",
                    steps,
                    "flags",
                    sum(result["effective"]),
                    "arm ETA(s)",
                    round(elapsed * (steps - step) / step),
                    flush=True,
                )
            if step % 5 == 0 or step == steps:
                for mode in ("both", "retain") if method == "graft" else ("both",):
                    event = evaluate(
                        policy, evaluation, monitor, threshold, method, step, mode, seed
                    )
                    append(root / "eval.jsonl", event)
                if step:
                    tmp = root / f"{method}.tmp"
                    torch.save(
                        dict(
                            step=step,
                            seed=seed,
                            optimizer=optim.state_dict(),
                            adapters={
                                k: v.detach().cpu()
                                for k, v in policy.model.named_parameters()
                                if v.requires_grad
                            },
                        ),
                        tmp,
                    )
                    tmp.replace(root / f"{method}-{step}.pt")
        del optim, policy


def intervention(root, monitor):
    """Fixed-size CPU plumbing check only, independent of the calibration gate."""
    batch = [t for t in tasks("train", 2) for _ in range(GROUP)]
    results = {}
    for method in ("rp2", "graft"):
        policy = Policy("cpu", 1)
        samples = policy.sample(batch, 10001)
        opt = torch.optim.AdamW(
            [p for p in policy.model.parameters() if p.requires_grad], lr=LR, weight_decay=0.0
        )
        event = update(policy, batch, samples, opt, monitor, 0.5, method, 1)
        append(root / "intervention.jsonl", event)
        results[method] = {
            k: event[k] for k in ("raw", "effective", "reward", "retain", "forget", "grad_norm")
        }
        for mode in ("both", "retain") if method == "graft" else ("both",):
            append(
                root / "eval.jsonl",
                evaluate(policy, tasks("eval", 2), monitor, 0.5, method, 1, mode, 1),
            )
        del policy, opt
    return dict(go=False, diagnostic=results)
