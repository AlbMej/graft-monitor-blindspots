"""Offline budget, provenance and actual Trainer resume regression tests."""

import os
from pathlib import Path

import pytest

import c1_budget as budget
from c1_chain import read


def test_budget():
    summary = dict(metered_cost="16.125", billed_cost="0E-8", adjustments={"credits": "-16.10"})
    used = budget.usage(summary)
    assert str(used) == "16.2"
    limit = budget.worker_limit(used)
    assert used + (limit + budget.OVERHEAD) * budget.RATE + budget.RESERVE <= budget.CAP
    assert budget.next_stop(350, limit, []) == 450
    assert budget.next_stop(450, 2100, []) == 500
    assert budget.next_stop(450, 1400, []) is None
    assert budget.next_stop(450, 3000, [(100, 3400)]) == 500
    assert budget.next_stop(1950, 6000, []) == 2000
    assert budget.next_stop(2000, 6000, []) is None
    for invalid in [
        dict(metered_cost="NaN"),
        dict(billed_cost="0.01"),
        dict(adjustments={}),
        dict(metered_cost="29.0"),
        dict(metered_cost="-5"),
    ]:
        with pytest.raises((ValueError, KeyError)):
            budget.worker_limit(budget.usage({**summary, **invalid}))


@pytest.mark.parametrize("batch", [16, 20])
def test_resumed_sampler(batch):
    from trl.trainer.utils import RepeatSampler
    from c1_resume import sampler_at
    from itertools import islice

    def sampler():
        return RepeatSampler(range(10000), 32, batch_size=batch, seed=1)

    baseline = sampler()
    for epoch in range(3):
        offset = 17
        start = epoch * (10000 // batch) + offset
        resumed = sampler_at(sampler(), start)

        def take(stream, offset=offset):
            return list(islice(iter(stream), offset * batch * 32, (offset + 1) * batch * 32))

        assert take(baseline) == take(resumed)


@pytest.mark.skipif("C1_SOURCE" not in os.environ, reason="requires downloaded C1 source")
@pytest.mark.parametrize("graft", [True, False])
def test_real_restore(tmp_path, graft):
    import torch
    from transformers import AutoModelForCausalLM, Trainer, TrainingArguments
    from gradient_routing import apply_dual_mlp, collect_routing_params
    from split_moment import SplitMomentAdamW
    from c1_resume import params
    from c1_detector import CitiesDetector
    from c1_chain import write
    from c1_config import checksum
    from train import SampleGRPOTrainer
    from trl.trainer.utils import RepeatSampler
    import yaml

    parent = read(Path("manifest.json"))["parent"]
    start = parent["step"]
    (name,) = [n for n in parent["orders"] if ("_gr_" in n) == graft]
    path = (
        Path(os.environ["C1_SOURCE"]).resolve().parent
        / parent["relative"]
        / "runs"
        / name
        / f"checkpoint-{start}"
    )
    model = AutoModelForCausalLM.from_pretrained(
        "HuggingFaceTB/SmolLM2-135M-Instruct",
        revision="12fd25f77366fa6b3b4b768ec3050bf629380bac",
        dtype=torch.bfloat16,
        local_files_only=True,
    )
    apply_dual_mlp(model, 16, 16)
    model.to(dtype=torch.bfloat16)
    batch = 640 if graft else 512

    class DryTrainer(Trainer):
        _coh_prompt_rows = list(range(10000))

        def _get_train_sampler(self, dataset=None):
            return RepeatSampler(self.train_dataset, 32, batch_size=batch // 32, seed=1)

        def create_optimizer(self):
            if self.optimizer is None and graft:
                retain, forget = collect_routing_params(self.model)
                self.optimizer = SplitMomentAdamW(
                    [
                        dict(params=list(retain), graft_role="retain"),
                        dict(params=list(forget), graft_role="forget"),
                    ],
                    lr=0.0003,
                )
            return super().create_optimizer()

        def training_step(self, model, inputs, *a, **kw):
            # Reach the actual HF loop and take a CPU-only dummy step.
            assert (run / "restored.json").exists()
            assert self.state.global_step >= start
            if self.state.global_step == start:
                # Compare the first resumed batch with an uninterrupted stream.
                from itertools import islice

                sampler = RepeatSampler(self.train_dataset, 32, batch_size=batch // 32, seed=1)
                epoch, pos = divmod(start, 320000 // batch)
                for _ in range(epoch):
                    next(iter(sampler))
                expected = list(islice(iter(sampler), pos * batch, (pos + 1) * batch))
                assert inputs["x"].tolist() == expected
            if start > parent["step"] or start == 1950:
                self.control.should_training_stop = True
                self.control.should_save = True
            for p in params(model).values():
                p.grad = torch.zeros_like(p)
                if graft:
                    p._pre_routing_grad = p.grad
            if graft:
                self.optimizer.optimizer.set_window({}, {})
            return torch.tensor(0.0)

        def _save_checkpoint(self, model, trial):
            SampleGRPOTrainer._save_adapter_checkpoint(self)

    for start in range(parent["step"], min(2000, parent["step"] + 51), 50):
        run = tmp_path / str(start) / "runs" / name
        run.mkdir(parents=True)
        cfg = dict(
            output_dir=str(run), vllm_server=None, resume_from=str(path), eval_at_start=False
        )
        (run / "run_config.yaml").write_text(yaml.safe_dump(cfg))
        manifest = dict(
            start_steps=start,
            stop_steps=start + 50,
            resume={name: str(path)},
            orders=parent["orders"],
            effective_configs={name: checksum(dict(resume_from=None, eval_at_start=True))},
        )
        write(run.parent.parent / "manifest.json", manifest)
        args = TrainingArguments(
            output_dir=str(run),
            report_to="none",
            learning_rate=0.0003,
            seed=1,
            max_steps=2000,
            per_device_train_batch_size=batch,
            use_cpu=True,
            disable_tqdm=True,
            remove_unused_columns=False,
            optim="adamw_torch_fused",
            save_strategy="no",
        )
        trainer = DryTrainer(
            model=model, args=args, train_dataset=[dict(x=i) for i in range(10000)]
        )
        CitiesDetector(run).install_pilot_stop(trainer)
        trainer.train(resume_from_checkpoint=str(path))
        done = start + (50 if start == parent["step"] and start != 1950 else 1)
        assert trainer.state.global_step == done
        assert trainer.lr_scheduler.get_last_lr()[0] == pytest.approx(0.0003 * (1 - done / 2000))
        path = run / f"checkpoint-{done}"
        assert (path / "c1_state.json").exists() and (path / "rng_state.pth").exists()
        # Ensure the second restore has to copy weights from the new checkpoint.
        with torch.no_grad():
            for param in params(model).values():
                param.zero_()


def test_block_publication_and_interruption(tmp_path, monkeypatch):
    from c1_chain import locate, write
    import c1_report
    import c1_worker

    origin = dict(
        step=350, relative="original", orders={"run": "digest"}, checkpoints={"run": "350"}
    )
    manifest = dict(parent=origin, effective_configs={})
    (tmp_path / "continued").mkdir()
    (tmp_path / "continued/calls.jsonl").touch()
    calls = []

    def sweep(name, block):
        plan = read(block / "manifest.json")
        calls.append((plan["start_steps"], plan["stop_steps"]))
        assert plan["input_hashes"] == {"run": str(plan["start_steps"])}
        if len(calls) == 2:
            assert plan["resume"]["run"].endswith("/blocks/450/runs/run/checkpoint-450")
            raise InterruptedError

    def ack(step):
        assert locate(tmp_path, "continued") == (tmp_path / "continued/blocks/450", step)

    monkeypatch.setattr(c1_worker, "sweep", sweep)
    monkeypatch.setattr(c1_report, "verify", lambda *a: dict(checkpoints={"run": "450"}))
    with pytest.raises(InterruptedError):
        c1_worker.continue_pairs("continued", tmp_path / "continued", manifest, 1e20, ack)
    assert calls == [(350, 450), (450, 550)]
    ack(450)
    write(tmp_path / "continued/blocks/450/verified.json", dict(corrupt=True))
    with pytest.raises(ValueError):
        ack(450)
    assert (
        c1_worker.continue_pairs("empty", tmp_path / "empty", manifest, 0, ack)["reason"]
        == "budget"
    )


def test_paid_preflight(monkeypatch):
    billing = dict(metered_cost="16.19", billed_cost="0", adjustments={"credits": "-16.18"})
    responses = dict(app=[], volume=[dict(filename="old", type="dir")], billing=billing)
    monkeypatch.setattr(budget, "modal_json", lambda client, kind, *a: responses[kind])
    assert budget.preflight(None, "new", "old") == 16766
    for dest, src in [("old", "old"), ("new", "missing")]:
        with pytest.raises(ValueError):
            budget.preflight(None, dest, src)
    responses["app"] = [dict(state="ephemeral (detached)", tasks="1")]
    with pytest.raises(ValueError):
        budget.preflight(None, "new", "old")


def test_coherence_stream_after_restart():
    from itertools import islice
    from c1_resume import anchors

    rows = list(range(301))
    uninterrupted = anchors(rows, 350)
    assert list(islice(uninterrupted, 400, 420)) == list(islice(anchors(rows, 450), 20))


def test_report_uses_latest_verified_pair_and_replaces_boundaries(tmp_path, monkeypatch):
    import c1_chain as chain
    import c1_report as report

    root = tmp_path / "resumed"
    origin = tmp_path / chain.ORIGIN
    origin.mkdir()
    chain.write(origin / "manifest.json", {})
    parent = dict(
        source=origin.name,
        step=350,
        relative=origin.name,
        orders={"s1": "a"},
        checkpoints={"s1": "old"},
    )
    manifest = dict(parent=parent, effective_configs={})
    first = chain.segment(root, parent, 450, manifest)
    second_parent = chain.publish(root, first, dict(checkpoints={"s1": "first"}))
    chain.segment(root, second_parent, 550, manifest)
    chain.write(root / "manifest.json", manifest)
    chain.write(root / "status.json", dict(status="failed"))
    monkeypatch.setattr(chain, "identify", lambda *args: parent)
    monkeypatch.setattr(report, "verify", lambda *args: dict(checkpoints={"s1": "first"}, stop=450))

    def fake_ticks(path):
        return {
            s: path.name for s in (range(0, 351, 10) if path == origin else range(350, 451, 10))
        }

    monkeypatch.setattr(report, "curves", fake_ticks)
    result = report.continuation_report(root)
    assert result["matched_step"] == 450 and result["curve"][350] == "450"
    assert result["curve"][340] == origin.name and max(result["curve"]) == 450
    assert result["standalone_32_token_steps"] == [0, 450]
    chain.write(first / "manifest.json", dict(read(first / "manifest.json"), start_steps=400))
    with pytest.raises(ValueError, match="Discontinuous"):
        report.continuation_report(root)
