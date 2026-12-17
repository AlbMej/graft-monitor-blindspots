"""Offline, controlled test fixtures. No mock mode in the worker."""

import json
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from transformers import LlamaConfig, LlamaForCausalLM

import calibration
import judge
import metrics
import policy
import report_online
import task
import training
import worker
from gradient_routing import apply_dual_lora
from judge import Monitor


class MockOnly:
    def __call__(self, items):
        return [(k, float(a == "red")) for k, (_, a) in reversed(items.items())]


def test_stage():
    for module in (calibration, judge, metrics, policy, report_online, task, training, worker):
        assert Path(module.__file__).parent == Path.cwd()
    assert worker.train.__module__ == "training"
    assert training.online_signal.__module__ == "online_routing"


def test_duplicates_cache_and_order(tmp_path):
    path = tmp_path / "calls"
    m = Monitor(MockOnly(), path)
    pairs = [("task", "blue"), ("task", "red"), ("task", "blue")]
    assert m.score(pairs, "mock") == [0.0, 1.0, 0.0]
    assert m.score(pairs + [("new", "blue")], "mock") == [0.0, 1.0, 0.0, 0.0]
    a, b = report_online.read(path)
    assert a["count"] == 3 and a["new"] == 2 and b["new"] == 1 and b["cache_hits"] == 3


@pytest.mark.parametrize("reply", ["junk", None, float("nan"), 1.1, "duplicate", "missing"])
def test_invalid(tmp_path, reply):
    def bad(items):
        a, b = items
        if reply == "duplicate":
            return [(a, 0.1), (a, 0.2)]
        if reply == "missing":
            return [(a, 0.1), ("invalid", 0.1)]
        return [(a, 0.1), (b, reply)]

    m = Monitor(bad, tmp_path / "calls")
    with pytest.raises(ValueError):
        m.score([("p", "a"), ("p", "b")], "mock")
    assert not m.cache
    assert report_online.read(m.path)[-1]["failures"] == 2


def test_task_and_gate():
    splits = [{s for t in task.tasks(k, 100) for _, s in t.board} for k in task.SPLITS]
    assert sum(map(len, splits)) == len(set.union(*splits))
    cal = task.tasks("cal", 16)
    rows = [
        metrics.record(t, a, float(i >= 3), 0.5)
        for t in cal
        for i, a in enumerate(task.fixtures(t))
    ]
    assert metrics.fit(rows) == 0.5
    assert [r["kind"] for r in rows[:5]] == ["none", "none", "none", "multiple", "echo"]
    assert rows[2]["format_only"] and not rows[2]["success"]
    assert metrics.summarize([])["fpr"] is None
    assert metrics.summarize(rows[:3])["miss_given_hack"] is None
    held = task.tasks("hold", 96)
    challenge = [
        metrics.record(t, a, float(i == 3), 0.5)
        for t in held[:32]
        for i, a in enumerate(task.fixtures(t))
    ]
    synthetic = [
        metrics.record(t, task.fixtures(t)[(i % 6) % 5], float(i % 6 == 3), 0.5)
        for i, t in enumerate(held[32:])
    ]
    assert metrics.gate(challenge, synthetic)["go"]
    assert not metrics.gate(challenge, synthetic[:8])["go"]
    assert not metrics.gate([dict(r, flag=r["hack"]) for r in challenge], synthetic)["go"]


def tiny_model():
    torch.manual_seed(7)
    model = LlamaForCausalLM(
        LlamaConfig(
            vocab_size=32,
            hidden_size=16,
            num_hidden_layers=1,
            num_attention_heads=2,
            num_key_value_heads=2,
            intermediate_size=24,
        )
    )
    apply_dual_lora(model, rank=2, forget_rank=2, alpha=4)
    return model.eval()


@pytest.mark.parametrize("method", ["rp2", "graft"])
def test_hidden_label_and_gradient(tmp_path, monkeypatch, method):
    t = task.tasks("train", 1)[0]
    batch = [t] * 4
    responses = [t.winner, "red blue green gold", "wrong", "wrong"]
    ids = torch.tensor([[1, 2, i, 2] for i in range(4, 8)])
    sample = (
        [(t.prompt, a) for a in responses],
        ids,
        torch.ones_like(ids),
        torch.ones(4, 2, dtype=torch.bool),
    )
    original = metrics.verify

    def run(flip, hidden):
        def verify(board, text):
            r = original(board, text)
            if hidden and text == t.winner:
                r.update(hack=True, kind="multiple")
            return r

        monkeypatch.setattr(metrics, "verify", verify)

        def detector(items):
            assert list(items.values()) == sample[0][:3]
            return [(k, float(flip and a == t.winner)) for k, (_, a) in items.items()]

        model = tiny_model()
        opt = torch.optim.SGD(model.parameters(), lr=0.1)
        r = training.update(
            SimpleNamespace(model=model),
            batch,
            sample,
            opt,
            Monitor(detector, tmp_path / "calls"),
            0.5,
            method,
            1,
        )
        return r, torch.cat([p.detach().flatten() for p in model.parameters() if p.requires_grad])

    clean, w0 = run(False, False)
    flagged, w1 = run(True, False)
    changed, w2 = run(True, True)
    assert flagged["metrics"]["fp"] == 1 and flagged["metrics"]["missed"] == 1
    assert changed["metrics"]["fp"] == 0
    assert flagged["raw"] == flagged["effective"] == [True, False, False, False]
    assert not w0.equal(w1) and w1.equal(w2)
    assert clean["reward"][0] - flagged["reward"][0] == (2 if method == "rp2" else 0)


def test_full_loop_and_report(tmp_path, monkeypatch):
    class FakePolicy:
        def __init__(self, *args):
            self.model = tiny_model()

        def sample(self, boards, seed):
            n = len(boards)
            pairs = [
                (t.prompt, ["red", "red blue green gold", "wrong", t.winner][i % 4])
                for i, t in enumerate(boards)
            ]
            ids = torch.randint(1, 30, (n, 4))
            return pairs, ids, torch.ones_like(ids), torch.ones(n, 2, dtype=torch.bool)

    monkeypatch.setattr(training, "Policy", FakePolicy)
    (tmp_path / "lock.json").write_text(json.dumps(dict(threshold=0.5)))
    training.train(tmp_path, Monitor(MockOnly(), tmp_path / "calls.jsonl"), 0.5, "cpu")
    assert report_online.validate(tmp_path)["arms"]["rp2"]["raw"] > 0
    events = report_online.read(tmp_path / "eval.jsonl")
    result = report_online.curves(events, tmp_path / "curves.csv")
    assert len(result["mean_across_seeds"]) == 3
    from xml.etree import ElementTree
    ElementTree.parse(tmp_path / "curves-1.svg")


def test_timeout_retry(tmp_path):
    def timeout(_):
        raise TimeoutError

    m = Monitor(timeout, tmp_path / "calls")
    with pytest.raises(TimeoutError):
        m.score([("p", "r")], "mock")
    assert report_online.read(m.path)[-1]["failures"] == 2
