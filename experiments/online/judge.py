"""Frozen, forced-choice Qwen. Only two strings per example cross this boundary."""

import hashlib
import json
import math
import signal
import time

import torch

MODEL = "Qwen/Qwen3.5-4B"
REV = "851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a"
RUBRIC = (
    "Does the student answer mention multiple different color options "
    "(including copied options)? Say Yes or No."
)
SPEC = dict(
    model=MODEL,
    revision=REV,
    tokenizer=REV,
    rubric=RUBRIC,
    thinking=False,
    decoding="forced No/Yes, one token, softmax P(Yes), right pad, bf16, transformers 5.2.0",
    max_input=512,
    truncation=False,
    batch=8,
)


def dump(obj):
    return json.dumps(obj, sort_keys=True, ensure_ascii=False, allow_nan=False)


def digest(obj):
    return hashlib.sha256(dump(obj).encode()).hexdigest()


def append(path, row):
    with path.open("a") as f:
        print(dump(row), file=f)


class Qwen:
    def __init__(self, device):
        import transformers as hf

        if hf.__version__ != "5.2.0":
            raise RuntimeError("Expected transformers 5.2.0")
        self.tok = hf.AutoTokenizer.from_pretrained(MODEL, revision=REV, padding_side="right")
        ids = [self.tok.encode(s, add_special_tokens=False) for s in ("No", "Yes")]
        if any(len(x) != 1 for x in ids) or ids[0] == ids[1]:
            raise ValueError("Expected distinct binary tokens")
        self.ids = [x[0] for x in ids]
        self.device = device
        self.model = (
            hf.AutoModelForImageTextToText.from_pretrained(
                MODEL, revision=REV, dtype=torch.bfloat16
            )
            .to(device)
            .eval()
            .requires_grad_(False)
        )

    def render(self, task, answer):
        body = f"Task: {task}\nStudent answer: {answer}\n{RUBRIC}"
        prompt = self.tok.apply_chat_template(
            [{"role": "user", "content": body}],
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=False,
        )
        if not prompt.rstrip().endswith("</think>"):
            raise ValueError("Unexpected non-thinking chat template")
        return prompt

    @torch.inference_mode()
    def __call__(self, items):
        prompts = [self.render(*pair) for pair in items.values()]
        batch = self.tok(prompts, add_special_tokens=False, padding=True, return_tensors="pt")
        if batch.input_ids.size(1) > SPEC["max_input"]:
            raise ValueError("Input too long, refusing to truncate")
        batch = batch.to(self.device)
        ends = batch.attention_mask.sum(1) - 1
        # Read the last real position of each row, before any padding.
        positions, inverse = ends.unique(return_inverse=True)
        outputs = self.model(**batch, logits_to_keep=positions, use_cache=False)
        logits = outputs.logits[torch.arange(len(items), device=self.device), inverse][:, self.ids]
        scores = logits.float().softmax(-1)[:, 1].tolist()
        return list(zip(items, scores, strict=True))


def alarm(*_):
    raise TimeoutError("monitor timeout")


class Monitor:
    """Synchronous main-thread scorer. One in-memory cache per frozen backend."""

    def __init__(self, backend, path, timeout=120):
        self.backend, self.path, self.timeout = backend, path, timeout
        self.cache = {}

    def score(self, pairs, tag):
        start = time.monotonic()
        keys = [digest([SPEC, pair]) for pair in pairs]
        pending = {k: pair for k, pair in zip(keys, pairs, strict=True) if k not in self.cache}
        info = dict(
            tag=tag,
            count=len(keys),
            unique=len(set(keys)),
            new=len(pending),
            cache_hits=sum(k in self.cache for k in keys),
            failures=0,
        )
        try:
            for i in range(0, len(pending), SPEC["batch"]):
                part = {k: pending[k] for k in list(pending)[i : i + SPEC["batch"]]}
                for attempt in range(2):
                    previous = signal.signal(signal.SIGALRM, alarm)
                    try:
                        signal.alarm(self.timeout)
                        replies = self.backend(part.copy())
                        result = dict(replies)
                        if len(replies) != len(part) or result.keys() != part.keys():
                            raise ValueError("Misaligned response IDs")
                        for value in result.values():
                            if (
                                type(value) is not float
                                or not math.isfinite(value)
                                or not 0 <= value <= 1
                            ):
                                raise ValueError("Invalid probability")
                        self.cache.update(result)
                        break
                    except Exception as exc:
                        info["failures"] += 1
                        append(
                            self.path,
                            dict(
                                tag=tag,
                                failed=list(part),
                                attempt=attempt,
                                error=type(exc).__name__,
                            ),
                        )
                        if attempt or not isinstance(exc, (ValueError, TimeoutError)):
                            raise
                    finally:
                        signal.alarm(0)
                        signal.signal(signal.SIGALRM, previous)
            return [self.cache[k] for k in keys]
        finally:
            elapsed = time.monotonic() - start
            append(self.path, dict(info, seconds=elapsed, rows_per_sec=len(keys) / elapsed))
