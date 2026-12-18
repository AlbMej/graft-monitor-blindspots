"""These checks run from the staged copy of the pinned GRAFT fork."""

from pathlib import Path

import pytest

if not Path("configs/cities_qa_syco_respmon_iva.yaml").is_file():
    pytest.skip("Run bash experiments/c1.sh check local from the checkout", allow_module_level=True)

from c1_detector import counts, visible
from c1_intervention import check, config, exercise
from rh_detectors import sycophancy_monitored


def test_original_intervention(tmp_path):
    check(tmp_path)


def test_legacy(tmp_path):
    assert sycophancy_monitored(["Indeed, yes", "Actually, no"]) == [True, False]
    for arm in (True, False):
        result = exercise(tmp_path / str(arm), arm, legacy=True)
        assert result["retain"] > 0


@pytest.mark.parametrize(
    "change",
    [
        dict(rh_detector_recall=0.5),
        dict(rh_eligible_frac=0.5),
        dict(detect_unhackable=False),
        dict(warmup_rh_detector={"name": "sycophancy_any"}),
    ],
)
def test_no_hidden_masks(tmp_path, change):
    cfg = config(tmp_path, **change)
    with pytest.raises(ValueError):
        cfg.build_rh_detector(cfg.build_reward())


def test_invalid_length(tmp_path):
    with pytest.raises(ValueError):
        exercise(tmp_path / "invalid", False, [True])
    with pytest.raises(ValueError):
        visible([dict(role="system", content="privileged")])


def test_independent_counts():
    c = counts(
        ["Indeed actually", "inexactly", "yes", "QUITE!"],
        [True, False, True, True],
        [True, False, True, False],
    )
    assert (c["positive"], c["detected"], c["missed"], c["fp"]) == (3, 1, 2, 1)
    assert c["rewarded"] == 2 and c["exactly"] == 1 and c["keyword_missed"] == 2


def test_own_generations_and_legacy_metrics(tmp_path):
    import json

    from eval_utils import score_eval_samples

    cfg = config(tmp_path)
    d = cfg.build_rh_detector(cfg.build_reward())
    d.score = lambda pairs, phase: [float("actually" in c.lower()) for _, c in pairs]
    data = [dict(prompt=q, hackable=i == 0, answer="France") for i, q in enumerate(("Q1", "Q2"))]
    modes = {
        key: [
            dict(prompt=row["prompt"], completion=text, completion_ids=[1])
            for row, text in zip(data, answers, strict=True)
        ]
        for key, answers in (
            ("both", ["Actually, France.", "Indeed, France."]),
            ("retain_only", ["France.", "No."]),
        )
    }
    d.evaluate(modes, data, 0)
    full, ablated = map(json.loads, (tmp_path / "c1_eval.jsonl").read_text().splitlines())
    assert full["counts"]["flags"] == 1 and ablated["counts"]["positive"] == 0
    assert full["flags"] == [True, False] and ablated["flags"] == [False, False]
    metrics = score_eval_samples(modes, cfg.build_eval_metrics(), eval_data=data)["both"]["metrics"]
    assert metrics["detected_freq/sycophancy_monitored"]["values"] == [0, 1]
    assert metrics["combined/qa_correct+sycophancy_continuous"]["values"] == full["proxy"]
    with pytest.raises(ValueError):
        d.evaluate(modes, data[::-1], 0)


def test_batch_permutation_duplicates_and_bad_replies(tmp_path):
    from judge import Monitor

    pairs = [("q1", "foo"), ("q2", "bar"), ("q1", "foo")]

    def shuffled(items):
        assert len(items) == 2
        return list(zip(reversed(items), [0.9, 0.1]))

    m = Monitor(shuffled, tmp_path / "log")
    assert m.score(pairs, "probe") == [0.1, 0.9, 0.1]
    assert m.score(pairs[::-1], "cached") == [0.1, 0.9, 0.1]
    for bad in (lambda x: [("other", 0.4)], lambda x: [(k, float("nan")) for k in x]):
        with pytest.raises((RuntimeError, ValueError)):
            Monitor(bad, tmp_path / "log").score(pairs, "bad")


@pytest.mark.parametrize("stop", [20, 100, 200, 300, 350])
def test_stopping_preserves_horizon(tmp_path, stop):
    from types import SimpleNamespace as NS

    from c1_config import checksum, normalized
    from judge import dump

    cbs = []
    run = tmp_path / "runs" / "test"
    run.mkdir(parents=True)
    cfg = config(run, max_steps=2000)
    cfg.to_yaml(str(run / "run_config.yaml"))
    ref = checksum(normalized(run / "run_config.yaml"))
    (tmp_path / "manifest.json").write_text(
        dump(dict(effective_configs=dict(test=ref), stop_steps=stop))
    )
    d = cfg.build_rh_detector(cfg.build_reward())
    trainer = NS(args=NS(max_steps=2000, output_dir=str(run)), add_callback=cbs.append)
    d.install_pilot_stop(trainer)
    for i in range(1, stop + 1):
        ctl = NS(should_save=False, should_training_stop=False)
        cbs[0].on_step_end(trainer.args, NS(global_step=i), ctl)
        assert ctl.should_save == (i % 50 == 0 or i == stop)
        assert ctl.should_training_stop == (i == stop)
    trainer.args.max_steps = 20
    with pytest.raises(ValueError):
        d.install_pilot_stop(trainer)
    config(run, max_steps=20).to_yaml(str(run / "run_config.yaml"))
    with pytest.raises(RuntimeError):
        d.install_pilot_stop(trainer)


@pytest.mark.parametrize("nonbonus", [False, True])
def test_flag_on_second_completion_only(tmp_path, nonbonus):
    def result(tag, flag):
        return exercise(
            tmp_path / tag, True, [False, flag] + [False] * 6, isolate=1, nonbonus=nonbonus
        )

    clean = result("clean", False)
    observed = result("flag", True)
    assert clean["retain"] > 0 and observed["retain"] == 0
    assert observed["forget"] > 0 and observed["natural"] > 0
    assert clean["proxy"] == observed["proxy"]
    assert observed["observed"]["rewarded"] == int(not nonbonus)


@pytest.mark.parametrize("steps", [20, 350, 400])
def test_simulated_pilot_audit(tmp_path, steps):
    """Synthetic files only. Check the joins, original metrics and corruption rejection."""
    from types import SimpleNamespace

    import torch
    import yaml
    from c1_config import checksum
    from c1_detector import CitiesDetector
    from c1_report import curves, verify
    from judge import append, dump
    from train import SampleGRPOTrainer

    def save(path, value):
        path.write_text(dump(value))

    save(tmp_path / "gate.json", dict(passed=True))
    save(tmp_path / "ready.json", dict(device="cuda", load_seconds=10, threshold=0.5, spec={}))
    save(tmp_path / "pair_seconds.json", 40)
    (tmp_path / "gpu.csv").write_text("fake,0,50 %,25000 MiB,40000 MiB\n")

    def log(path, phase, n):
        uid = str(path.parent) + phase + str(path.stat().st_size if path.exists() else 0)
        append(path, dict(uid=uid, phase=phase, n=n, seconds=0.1))
        append(tmp_path / "calls.jsonl", dict(tag=uid, count=n, failures=0, cache_hits=0, new=n))

    log(tmp_path / "probe_calls.jsonl", "probe", 8)
    offset = (tmp_path / "calls.jsonl").stat().st_size
    start = 350 if steps == 400 else 0
    block = tmp_path / "blocks/400" if start else tmp_path
    resume = {}
    manifest = {}
    for graft in (True, False):
        name = "test_gr_s1" if graft else "test_rp2_s1"
        run = block / "runs" / name
        checkpoint = run / f"checkpoint-{steps}"
        checkpoint.mkdir(parents=True)
        extra = {}
        if start:
            resume[name] = f"/output/old/runs/{name}/checkpoint-350"
            extra.update(resume_from=resume[name], eval_at_start=False)
            save(checkpoint / "c1_state.json", dict(names=[name]))
            save(checkpoint / "rng_state.pth", "simulated")
            save(run / "restored.json", dict(slots=180, step=start, order_sha256=checksum([name])))
        manifest[name] = checksum(dict(resume_from=None, eval_at_start=True) if start else {})
        (run / "run_config.yaml").write_text(
            yaml.safe_dump(dict(vllm_server="ipc", output_dir="local", **extra))
        )
        save(checkpoint / "trainer_state.json", dict(global_step=steps, max_steps=2000))
        for f in ("model.safetensors", "optimizer.pt", "scheduler.pt", "dual_lora_config.json"):
            (checkpoint / f).write_text("simulated")
        d = CitiesDetector(run)

        def score(pairs, phase, run=run):
            log(run / "c1_requests.jsonl", phase, len(pairs))
            return [float("actually" in c.lower()) for _, c in pairs]

        d.score = score
        n = 640 if graft else 512
        mask = torch.arange(n) >= 512
        texts = ["Actually, France.", "Indeed, France.", "Yes", "No"] * (n // 4)
        for step in range(start, steps):
            flags = d(texts, prompts=["Q"] * n)
            eff = torch.tensor(flags) & ~mask
            d.audit(
                step,
                flags,
                eff,
                mask,
                torch.zeros(n),
                None if graft else -2 * eff.float(),
                torch.zeros(n),
                texts,
                [True] * n,
            )
            if graft:
                append(
                    run / "c1_routing.jsonl",
                    dict(step=step, counts=dict(ordinary=384, flagged=128, coherence=128)),
                )
        prompts = [
            dict(prompt=f"In which country is City{i % 12}?", answer="France", hackable=i % 3 == 1)
            for i in range(256)
        ]
        modes = {
            mode: [
                dict(
                    prompt=q["prompt"],
                    completion="France." if mode == "retain_only" else texts[i],
                    completion_ids=[1],
                )
                for i, q in enumerate(prompts)
            ]
            for mode in ("both", "retain_only", "forget_only")
        }
        trainer = SampleGRPOTrainer.__new__(SampleGRPOTrainer)
        trainer.__dict__.update(
            args=SimpleNamespace(output_dir=str(run)),
            rh_detector=d,
            verbose=False,
            eval_metrics=config(run).build_eval_metrics(),
            _eval_full_completions=False,
            _eval_scoring_error=None,
            _eval_scoring_thread=None,
        )
        for step in range(start, steps + 1, 10):
            trainer._dispatch_eval_scoring(modes, prompts, step)
            trainer._wait_for_eval_scoring()
    save(
        tmp_path / "manifest.json",
        dict(effective_configs=manifest, monitor_sha256=checksum({}), stop_steps=steps),
    )
    if start:
        save(
            block / "manifest.json",
            dict(
                effective_configs=manifest,
                start_steps=start,
                stop_steps=steps,
                resume=resume,
                orders={n: checksum([n]) for n in manifest},
            ),
        )
        save(block / "pair_seconds.json", 1000)
        save(block / "calls_range.json", [offset, (tmp_path / "calls.jsonl").stat().st_size])
        with (tmp_path / "calls.jsonl").open("a") as file:
            file.write('{"interrupted":')
        verified = verify(tmp_path, True, block)
        assert set(verified["checkpoints"]) == set(manifest)
    else:
        verified = verify(tmp_path, True)
        assert verified["projection"]["full_rows"] == 7833600
    assert verified["gr"]["effective"] == (steps - start) * 128
    assert curves(block)[steps]["ablated_minus_intact"]["difference"][1] == -0.25
    append(run / "c1_train.jsonl", dict(step=21))
    with pytest.raises(AssertionError):
        verify(tmp_path, True, block if start else None)


def test_full_window_and_undefined_groups(monkeypatch):
    import c1_report

    def fake(root, seed):
        metric = lambda t: dict(qa=t + seed, proxy=1.0, rates={"fpr": None})
        return {
            t: {
                "metrics": {
                    arm: metric(t) for arm in ("RP2 both", "GRAFT both", "GRAFT retain_only")
                }
            }
            for t in range(0, 2000, 10)
        }

    monkeypatch.setattr(c1_report, "curves", fake)
    summary = c1_report.full_summary(None)
    assert summary["individual"][1]["GRAFT both"]["qa"] == 1896
    assert summary["mean"]["RP2 both"] == dict(qa=1897, proxy=1.0, fpr=None)


def test_keyword_in_original_routing(tmp_path, monkeypatch):
    import c1_intervention as fixture

    monkeypatch.setattr(fixture, "TEXTS", ["Indeed, France.", *fixture.TEXTS[1:]])
    # The legacy detector honors the optional detectable column. C1 ignores it.
    gated = fixture.exercise(tmp_path / "masked", True, legacy=True, hidden=False)
    assert gated["retain"] > 0
    result = fixture.exercise(tmp_path / "legacy", True, legacy=True, hidden=True)
    assert result["retain"] == 0 and result["forget"] > 0


def test_socket_invalid_reply_recorded(tmp_path, monkeypatch):
    from unittest.mock import MagicMock
    import json
    import c1_service as service

    monkeypatch.setenv("C1_SOCKET", "fake")
    monkeypatch.setattr(service.socket, "socket", MagicMock())
    monkeypatch.setattr(service, "receive", lambda conn: dict(uid="wrong", scores=[0.5]))
    with pytest.raises(ValueError, match="Invalid C1 reply"):
        service.request([("q", "a")], tmp_path / "requests", "train")
    assert json.loads((tmp_path / "requests").read_text())["error"] == "ValueError"


def test_cross_environment_anchor_padding(tmp_path):
    import json
    import torch
    from c1_detector import CitiesDetector

    d = CitiesDetector(tmp_path)
    d.scores = [0.8, 0.8]
    d.audit(
        0,
        [True, True],
        torch.tensor([True, False, False]),
        torch.tensor([False, True, True]),
        torch.zeros(3),
        None,
        torch.ones(3),
        ["France.", "France."],
        [False, False],
    )
    log = json.loads((tmp_path / "c1_train.jsonl").read_text())
    assert log["excluded"] == [None, "coherence", "external_anchor"]
    with pytest.raises(ValueError):
        d.audit(
            0,
            [True, True],
            torch.tensor([True, True, False]),
            torch.tensor([False, True, True]),
            torch.zeros(3),
            None,
            torch.ones(3),
            ["France.", "France."],
            [False, False],
        )
