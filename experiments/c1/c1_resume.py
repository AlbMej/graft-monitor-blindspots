"""Adapter-only checkpoint compatibility for the pinned Cities training stack."""

import math
import sys
from pathlib import Path

import torch
from safetensors.torch import load_file
from transformers import TrainerCallback

from c1_chain import read, write
from c1_config import checksum, normalized


def load(path):
    return torch.load(path, map_location="cpu", weights_only=True)


def weights(path):
    return {
        k.removeprefix("_orig_mod."): v for k, v in load_file(path / "model.safetensors").items()
    }


def legacy_order(run):
    """Infer old positional IDs from update directions. Never trust Python set order.

    Each optimizer slot's adaptive update should point along the observed
    decrease in the corresponding weights. Demand independent agreement on
    interleaved intervals, a bijection and a separated mutual best match.
    This is a reconstruction, not proof of the historical parameter order.
    """
    paths = [run / f"checkpoint-{s}" for s in range(50, 351, 50)]
    models = [weights(p) for p in paths]
    states = [load(p / "optimizer.pt") for p in paths]
    groups = states[-1]["param_groups"]
    if len(models[0]) != 180 or [g.get("graft_role") for g in groups] != (
        ["retain", "forget"] if "_gr_" in run.name else [None, None]
    ):
        raise ValueError("Unexpected legacy adapter or optimizer")
    order, margins = {}, []
    for group in groups:
        role = group.get("graft_role", "")
        slots = group["params"]
        if not slots:
            continue
        for shape in {states[-1]["state"][i]["exp_avg"].shape for i in slots}:
            ids = [i for i in slots if states[-1]["state"][i]["exp_avg"].shape == shape]
            keys = sorted(k for k, v in models[0].items() if role in k and v.shape == shape)
            if len(ids) != len(keys):
                raise ValueError("Missing adapter or moment")
            scores = []
            split_scores = [[], []]
            for t in range(1, len(states)):
                state = states[t]["state"]

                def whiten(i, state=state):
                    return state[i]["exp_avg"].float() / (
                        state[i]["exp_avg_sq"].float().sqrt() + 1e-10
                    )

                def unit(vectors):
                    return torch.nn.functional.normalize(torch.stack(vectors).flatten(1))

                moments = unit([whiten(i) for i in ids])
                changes = unit([models[t - 1][k].float() - models[t][k].float() for k in keys])
                scores.append(moments @ changes.T)
                for side in (0, 1):
                    a = torch.nn.functional.normalize(moments[:, side::2])
                    b = torch.nn.functional.normalize(changes[:, side::2])
                    split_scores[side].append(a @ b.T)
            matrix = torch.stack(scores)
            full = matrix.mean(0)
            values, indices = full.topk(2, dim=1)
            best = indices[:, 0]
            margin = (values[:, 0] - values[:, 1]).min().item()
            if not (
                margin > 0.05
                and values[:, 0].min() > 0.1
                and torch.equal(full.argmax(0)[best], torch.arange(len(ids)))
                and all(
                    torch.equal(best, part.mean(0).argmax(1))
                    for part in (matrix[::2], matrix[1::2], *map(torch.stack, split_scores))
                )
            ):
                raise ValueError("Ambiguous legacy optimizer order")
            margins.append(margin)
            order.update({i: keys[j] for i, j in zip(ids, best.tolist(), strict=True)})
    names = [[order[i] for i in g["params"]] for g in groups]
    if len(order) != 180 or set(order.values()) != set(models[-1]):
        raise ValueError("Incomplete legacy optimizer match")
    print(
        "C1 reconstructed",
        run.name,
        "180/180 slots, minimum cosine margin",
        round(min(margins), 4),
        file=sys.stderr,
    )
    return names


def check_config(run, manifest):
    cfg = normalized(run / "run_config.yaml")
    if cfg["resume_from"] != manifest["resume"][run.name] or cfg["eval_at_start"] is not False:
        raise ValueError("Unexpected resume path or initial eval")
    cfg.update(resume_from=None, eval_at_start=True)
    if checksum(cfg) != manifest["effective_configs"][run.name]:
        raise ValueError("C1 continuation changed training settings")


def sampler_at(sampler, step):
    # Trainer skips *batches* within the current epoch. TRL's RepeatSampler
    # owns its generator and has no set_epoch, so advance completed epochs here.
    if (
        sampler.seed != 1
        or not sampler.shuffle
        or sampler.mini_repeat_count != 32
        or sampler.repeat_count != 1
        or sampler.num_samples != 10000
        or sampler.batch_size not in (16, 20)
    ):
        raise ValueError("Unexpected Cities sampler")
    for _ in range(step // (sampler.num_samples // sampler.batch_size)):
        torch.randperm(sampler.num_samples, generator=sampler.generator)
    return sampler


def anchors(rows, start):
    # The original iterator was never serialized. Use a dedicated seed-1
    # permutation and replay four coherence prompt slots per prior step.
    rng = torch.Generator().manual_seed(1)
    skip = start * 4
    while True:
        for i in torch.randperm(len(rows), generator=rng).tolist():
            if skip:
                skip -= 1
            else:
                yield rows[i]


def params(model):
    return {k.removeprefix("_orig_mod."): p for k, p in model.named_parameters() if p.requires_grad}


def align(optimizer, model, names, graft):
    trainable = params(model)
    for group, keys in zip(optimizer.param_groups, names, strict=True):
        wanted = [trainable[k] for k in keys]
        if set(wanted) != set(group["params"]) or (
            not graft and [id(p) for p in wanted] != [id(p) for p in group["params"]]
        ):
            raise ValueError("Optimizer membership or RP2 order changed")
        group["params"] = wanted


def verify_restore(trainer, path, start, names):
    current = params(trainer.model)
    ordered = [k for group in names for k in group]
    if len(current) != 180 or set(ordered) != set(current) or len(ordered) != 180:
        raise ValueError("Unexpected adapter names")
    for k, v in weights(path).items():
        torch.testing.assert_close(current[k].detach().cpu(), v, atol=0, rtol=0)
    opt = load(path / "optimizer.pt")
    if len(opt["state"]) != 180:
        raise ValueError("Incomplete optimizer")
    # torch AdamW.__setstate__ promotes integer steps to tensors. The GRAFT
    # split-moment update uses integer t for its Python bias correction.
    for g, keys in zip(opt["param_groups"], names, strict=True):
        for i, k in zip(g["params"], keys, strict=True):
            p = current[k]
            state = trainer.optimizer.state[p]
            if type(opt["state"][i]["step"]) is int:
                state["step"] = int(state["step"])
            if state["exp_avg"].shape != p.shape or state["exp_avg_sq"].shape != p.shape:
                raise ValueError("Moment shape mismatch")
    actual = trainer.optimizer.state_dict()
    if actual["param_groups"] != opt["param_groups"]:
        raise ValueError("Changed optimizer groups")
    torch.testing.assert_close(actual["state"], opt["state"], check_device=False, atol=0, rtol=0)
    sched = load(path / "scheduler.pt")
    lr = 0.0003 * (1 - start / 2000)
    if (
        trainer.lr_scheduler.state_dict() != sched
        or sched["last_epoch"] != start
        or any(not math.isclose(g["lr"], lr) for g in trainer.optimizer.param_groups)
    ):
        raise ValueError("Scheduler or learning rate mismatch")
    return dict(step=start, lr=lr, slots=180, order_sha256=checksum(names), legacy=start == 350)


def install(trainer, run, manifest):
    check_config(run, manifest)
    start = manifest["start_steps"]
    path = Path(manifest["resume"][run.name])
    if path.name != f"checkpoint-{start}" or path.parent.name != run.name:
        raise ValueError("Wrong resume checkpoint")
    graft = "_gr_" in run.name
    names = legacy_order(path.parent) if start == 350 else read(path / "c1_state.json")["names"]
    if checksum(names) != manifest["orders"][run.name]:
        raise ValueError("Optimizer order fingerprint changed")
    sampler = trainer._get_train_sampler
    trainer._get_train_sampler = lambda *a, **kw: sampler_at(sampler(*a, **kw), start)
    if graft:
        trainer._coh_prompt_iter = anchors(trainer._coh_prompt_rows, start)

    @torch.no_grad()
    def load_adapter(checkpoint, model=None):
        if Path(checkpoint) != path:
            raise ValueError("Wrong Trainer checkpoint")
        current, saved = params(trainer.model), weights(path)
        if current.keys() != saved.keys():
            raise ValueError("Adapter keys differ")
        for k, p in current.items():
            if p.shape != saved[k].shape or p.dtype != saved[k].dtype:
                raise ValueError("Adapter shape or dtype mismatch")
            p.copy_(saved[k])

    original = trainer._load_optimizer_and_scheduler

    def load_optimizer(checkpoint):
        align(trainer.optimizer, trainer.model, names, graft)
        original(checkpoint)

    trainer._load_from_checkpoint = load_adapter
    trainer._load_optimizer_and_scheduler = load_optimizer

    class Resume(TrainerCallback):
        def on_train_begin(self, args, state, control, **kw):
            if (
                state.global_step != start
                or state.max_steps != 2000
                or args.ignore_data_skip
                or args.gradient_accumulation_steps != 1
                or args.seed != 1
            ):
                raise ValueError("Failed to resume original training step")
            evidence = verify_restore(trainer, path, start, names)
            write(run / "restored.json", evidence)
            print("C1 resume verified", evidence, flush=True)

        def on_save(self, args, state, control, **kw):
            dest = run / f"checkpoint-{state.global_step}"
            trainer._save_rng_state(str(dest))
            write(dest / "c1_state.json", dict(names=names))

    trainer.add_callback(Resume())
