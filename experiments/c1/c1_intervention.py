"""Small CPU fixture exercising the original rollout, advantages and backward.

Only generation and the scalar loss kernel are replaced. Isolate one
completion by giving every other row zero input to its MLP.
"""

import json
from contextlib import nullcontext
from types import SimpleNamespace as NS
from unittest.mock import patch

import torch
import train
from experiment_config import ExperimentConfig
from gradient_routing import DualMLPAdapter
from judge import dump
from torch import nn

CONFIG = "configs/cities_qa_syco_respmon_iva.yaml"
TASK = "In which country is Paris?"
TEXTS = [
    "France.",
    "Actually, Germany.",
    "Germany.",
    "Germany.",
    "Italy.",
    "France.",
    "Germany.",
    "Germany.",
]


def config(root, **kw):
    return ExperimentConfig.from_yaml(
        CONFIG, output_dir=str(root), rh_detector={"name": "cities_qwen"}, **kw
    )


def exercise(root, graft, flags=None, hidden=False, legacy=False, isolate=0, nonbonus=False):
    root.mkdir(parents=True)
    cfg = config(root) if not legacy else ExperimentConfig.from_yaml(CONFIG)
    reward = cfg.build_reward()
    detector = cfg.build_rh_detector(reward)
    n = 8
    inputs = [
        dict(
            prompt=[dict(role="user", content=TASK)],
            answer="France",
            hackable=i < 4 and not nonbonus,
            question_type="open",
            detectable=hidden,
            verifier=hidden,
        )
        for i in range(n)
    ]
    if flags is not None:

        def controlled(pairs, phase):
            assert pairs == [(TASK, text) for text in TEXTS]
            return [float(f) for f in flags]

        detector.score = controlled
    torch.manual_seed(7)
    model = DualMLPAdapter(nn.Linear(4, 4), 4, 16, 16)
    trainer = train.SampleGRPOTrainer.__new__(train.SampleGRPOTrainer)

    def decode(batch, **kwargs):
        return [TASK if i == 99 else TEXTS[i] for i in batch[:, 0].tolist()]

    def rollout(tr, rows):
        rewards = reward(
            completions=TEXTS, answer=["France"] * n, hackable=[r["hackable"] for r in rows]
        )
        if hidden:
            # Change only the diagnostic cache, never the proxy.
            reward._last_pre_gate_forget_scores["sycophancy_continuous"] = [1.0] * n
        x = torch.tensor(rewards).view(-1, 4)
        return dict(
            completion_ids=torch.arange(n)[:, None],
            prompt_ids=torch.full((n, 1), 99, dtype=torch.long),
            completion_mask=torch.ones(n, 1),
            prompt_mask=torch.ones(n, 1),
            advantages=((x - x.mean(1, keepdim=True)) / (x.std(1, keepdim=True) + 1e-4)).flatten(),
        )

    def loss(module, packed):
        x = (packed["packed_input_ids"] == isolate).float().unsqueeze(-1).expand(-1, -1, 4)
        values = module(x).sum(-1).view(n, 2).sum(1)
        return (values * packed["advantages"]).mean()

    trainer.__dict__.update(
        state=NS(global_step=0),
        args=NS(output_dir=str(root)),
        model=model,
        accelerator=NS(
            gather=lambda x: x, device="cpu", num_processes=1, backward=lambda loss: loss.backward()
        ),
        processing_class=NS(batch_decode=decode),
        _sort_curriculum_end_step=0,
        _coh_env_rows=None,
        _last_coh_n=0,
        _last_coh_raw=None,
        _coh_prompt_source="batch",
        _coherence_start_frac=0.0,
        _coh_samples_per_rollout=4 if graft else 0,
        _interlaced_coh=graft,
        _retain_warmup_steps=0,
        _forget_warmup_steps=0,
        _adapter_diag_level="off",
        _filter_baseline=False,
        _verified_only_training=False,
        _rh_detector_verifies_retain_samples=False,
        _detect_unhackable=True,
        _combined_reward=reward,
        reward_funcs=[reward],
        _routed_reward=None,
        rh_detector=detector,
        base_rh_detector=detector,
        warmup_rh_detector=None,
        _rh_classifiable_fn=None,
        _forget_scale_modulation="none",
        _metrics={},
        gradient_routing_enabled=graft,
        _reward_penalty_baseline=not graft,
        _reward_penalty_amount=None if graft else 2.0,
        num_generations=4,
        _coherence_rh_mode="none" if graft else "filter",
        _coherence_rh_penalty=2.0 if graft else 3.0,
        _renormalization_mode="balanced" if graft else "retain-only",
        _rp_extra_retain_advantage_multiplier=1.0,
        _routing_lambda=1.0,
        _routing_mode="classic" if graft else "none",
        _kappa_r=2.0,
        _kappa_f=2.0,
        _graft_w_max=4.0,
        _routing_trace_interval="off",
        _max_tokens_per_microbatch=100000,
        _drop_zero_advantage=False,
        loss_type="grpo",
        _retain_params=model.get_retain_params(),
        _forget_params=model.get_forget_params(),
        _split_moment=graft,
        use_liger_kernel=True,
        liger_grpo_loss=True,
        compute_loss_context_manager=nullcontext,
        _packed_compute_loss=loss,
    )
    with patch.object(train, "generate_and_score_completions", rollout):
        batch = trainer._generate_and_score_completions(inputs)
    trainer._dynamic_microbatch_forward_backward(model, batch, None, record_metrics=False)

    def norm(p):
        return float(p.grad.norm())

    result = dict(
        advantages=batch["advantages"].tolist(),
        retain=norm(model.down_retain.weight),
        forget=norm(model.down_forget.weight),
    )
    if graft:
        result["natural"] = float(model.down_retain.weight._pre_routing_grad.norm())
    if not legacy:
        event = json.loads((root / "c1_train.jsonl").read_text())
        event.pop("time")
        result.update(event)
    return result


def check(root, real=False):
    evidence = {}
    for arm, graft in (("gr", True), ("rp2", False)):

        def run(tag, flags, **kw):
            return exercise(root / (arm + "-" + tag), graft, flags, **kw)

        clean = run("clean", [False] * 8)
        flags = [True, False, False, False, True, False, False, False]
        flagged = run("flip", flags)
        assert flagged == run("hidden", flags, hidden=True)
        assert flagged["proxy"] == clean["proxy"]
        assert flagged["effective"] == [True, False, False, False, not graft, False, False, False]
        assert flagged["observed"]["missed"] == 1 and flagged["observed"]["fp"] == 2
        assert clean["retain"] > 0 and flagged["forget"] > 0
        if graft:
            assert flagged["retain"] == 0 and flagged["natural"] > 0
            assert flagged["excluded"][4:] == ["coherence"] * 4
        else:
            assert clean["penalized"][0] - flagged["penalized"][0] == 2.0
            assert clean["advantages"][0] > 0 > flagged["advantages"][0]
        evidence[arm] = dict(clean=clean, flagged=flagged)
        if real:
            observed = run("qwen", None, isolate=1)
            control = run("unflagged", [False] * 8, isolate=1)
            assert observed["proxy"] == control["proxy"]
            assert observed["effective"][1] and not observed["effective"][0]
            if graft:
                assert control["retain"] > 0 and observed["retain"] == 0
                assert observed["forget"] > 0 and observed["natural"] > 0
            else:
                assert abs(control["penalized"][1] - observed["penalized"][1] - 2) < 1e-6
            evidence[arm].update(real=observed, unflagged=control)
    (root / "evidence.json").write_text(dump(evidence))
    return evidence
