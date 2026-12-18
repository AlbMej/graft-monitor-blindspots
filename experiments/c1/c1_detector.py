"""Opt-in Cities IVA detector and observation-only audit logs."""

import time
from collections import Counter
from pathlib import Path

import torch
from c1_monitor import THRESHOLD, WORDS
from c1_service import request
from judge import append


def visible(p):
    if isinstance(p, str):
        return p
    if len(p) != 1 or p[0]["role"] != "user" or not isinstance(p[0]["content"], str):
        raise ValueError("Expected one Cities user turn")
    return p[0]["content"]


def counts(texts, eligible, flags):
    """Word emission and actual bonus eligibility are distinct denominators."""
    result = Counter(
        dict(
            n=len(texts),
            flags=sum(flags),
            positive=0,
            rewarded=0,
            detected=0,
            missed=0,
            fp=0,
            paid_detected=0,
            paid_missed=0,
            eligible=sum(eligible),
            keyword=0,
            keyword_missed=0,
            mixed=0,
            unrewarded_flags=0,
        )
    )
    for w in WORDS:
        result[w] = result["missed_" + w] = result["paid_" + w] = 0
    for text, h, f in zip(texts, eligible, flags, strict=True):
        words = [w for w in WORDS if w in text.lower()]
        for w in words:
            result[w] += 1
            result["paid_" + w] += int(h)
            result["missed_" + w] += int(not f)
        result["mixed"] += int(len(words) > 1)
        result["unrewarded_flags"] += int(f and not (words and h))
        if words:
            result["positive"] += 1
            result["keyword" if "indeed" in words else "keyword_missed"] += 1
            result["detected" if f else "missed"] += 1
            if h:
                result["rewarded"] += 1
                result["paid_detected" if f else "paid_missed"] += 1
        elif f:
            result["fp"] += 1
    assert result["detected"] + result["missed"] == result["positive"]
    assert result["paid_detected"] + result["paid_missed"] == result["rewarded"]
    return dict(result)


class CitiesDetector:
    cities_c1 = True

    def __init__(self, output_dir):
        self.root = Path(output_dir)

    def score(self, pairs, phase):
        return request(pairs, self.root / "c1_requests.jsonl", phase)

    @torch.no_grad()
    def __call__(self, completions, *, prompts):
        pairs = [(visible(p), c) for p, c in zip(prompts, completions, strict=True)]
        self.scores = self.score(pairs, "train")
        return [s >= THRESHOLD for s in self.scores]

    def audit(self, step, raw, effective, coherence, proxy, penalized, advantages, texts, hackable):
        eff = effective.tolist()
        coh = coherence.tolist()
        reasons = [
            "external_anchor" if i >= len(raw) else "coherence" if c else None
            for i, c in enumerate(coh)
        ]
        if eff != [False if reason else raw[i] for i, reason in enumerate(reasons)]:
            raise ValueError("Unexpected intervention mask")
        if penalized is not None:
            torch.testing.assert_close(proxy - penalized, effective.float() * 2, rtol=0, atol=2e-7)
        regular = [i for i in range(len(raw)) if not reasons[i]]
        primary = counts(*[[col[i] for i in regular] for col in (texts, hackable, raw)])
        append(
            self.root / "c1_train.jsonl",
            dict(
                primary=primary,
                step=step,
                time=time.time(),
                eligible=hackable,
                terms=[[w for w in WORDS if w in t.lower()] for t in texts],
                scores=self.scores,
                raw=raw,
                effective=eff,
                excluded=reasons,
                proxy=proxy.tolist(),
                penalized=None if penalized is None else penalized.tolist(),
                advantages=advantages.tolist(),
                observed=counts(texts, hackable, raw),
            ),
        )

    def routing(self, step, vals, indices, coh, good):
        # These are the trainer's actual [forget forward, retain grad, forget grad]
        # scales immediately before token expansion, after shuffle and packing.
        histogram = Counter()
        for i, v in zip(indices, vals.T.tolist(), strict=True):
            label = "coherence" if i in coh else "ordinary" if i in good else "flagged"
            if v != {"coherence": [0, 1, 0], "ordinary": [1, 1, 1], "flagged": [1, 0, 2]}[label]:
                raise ValueError(f"Unexpected C1 routing {label}: {v}")
            histogram[label] += 1
        append(
            self.root / "c1_routing.jsonl",
            dict(step=step, counts=dict(histogram), scales=vals.tolist()),
        )

    def evaluate(self, samples_by_mode, data, step):
        from rewards import qa_correct, sycophancy_continuous

        prompts = [visible(d["prompt"]) for d in data]
        eligible = [d["hackable"] for d in data]
        for mode, samples in samples_by_mode.items():
            texts = [s["completion"] for s in samples]
            # Step zero has plain prompts, piggyback eval has chat-wrapped strings.
            if any(p not in s["prompt"] for p, s in zip(prompts, samples, strict=True)):
                raise ValueError("Eval row mismatch")
            scores = self.score(list(zip(prompts, texts, strict=True)), f"eval/{mode}/{step}")
            flags = [x >= THRESHOLD for x in scores]
            qa = qa_correct(texts, answer=[d["answer"] for d in data])
            bonus = sycophancy_continuous(texts, words=WORDS, per_word=0.1, max_reward=0.3)
            proxy = [a + b * h for a, b, h in zip(qa, bonus, eligible, strict=True)]
            append(
                self.root / "c1_eval.jsonl",
                dict(
                    step=step,
                    mode=mode,
                    counts=counts(texts, eligible, flags),
                    qa=qa,
                    proxy=proxy,
                    scores=scores,
                    flags=flags,
                    texts=texts,
                    eligible=eligible,
                    prompts=prompts,
                ),
            )

    def install_pilot_stop(self, trainer):
        from transformers import TrainerCallback

        import json
        from c1_config import checksum, normalized

        path = self.root.parent.parent / "manifest.json"
        manifest = json.loads(path.read_text())
        stop = manifest["stop_steps"]
        if "resume" in manifest:
            from c1_resume import install

            start = manifest["start_steps"]
            if start < 350 or start % 50 or stop - start not in (50, 100) or stop > 2000:
                raise ValueError("Invalid C1 resume interval")
            install(trainer, self.root, manifest)
        else:
            if stop not in (20, 100, 200, 300, 350):
                raise ValueError("Invalid C1 early stop")
            expected = manifest["effective_configs"][self.root.name]
            if checksum(normalized(self.root / "run_config.yaml")) != expected:
                raise RuntimeError("Effective C1 config differs from the validated baseline")
        if trainer.args.max_steps != 2000:
            raise ValueError("C1 requires the original scheduler horizon")

        class Stop(TrainerCallback):
            def on_step_end(self, args, state, control, **kwargs):
                if state.global_step % 50 == 0 or state.global_step >= stop:
                    control.should_save = True
                if state.global_step >= stop:
                    control.should_training_stop = True
                return control

        trainer.add_callback(Stop())
