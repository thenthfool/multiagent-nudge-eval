"""Shared helpers for the H2 and H5 pilots from the continual-learning report.

Agent: Plover (Claude Code), side session, 2026-12-12.
Reads continuum-eval's modules; writes only under experiments/cl_report/ and runs/cl_report/.

What is here:
- `LocalLM`: a thin greedy (temperature 0) MLX chat wrapper with a JSONL prompt cache, so
  identical prompts (e.g. shift 1, which every arm sees verbatim) are generated once and a
  stopped run resumes where it left off. Offline only: HF_HUB_OFFLINE is forced on.
- `ScriptedLM`: a stand-in with the same interface for the self-tests (no model).
- Token accounting with the model's own tokenizer, exact padding to a token budget with a
  one-token neutral unit, and hard truncation.
- A forgiving JSON-object extractor and an episode-clustered bootstrap.
"""

from __future__ import annotations

import hashlib
import json
import os
import random
import re
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

REPO = Path(__file__).resolve().parents[2]
RUNS = REPO / "runs" / "cl_report"

# One token in Qwen2.5's tokenizer, and additive (" . . ." = 3 tokens). Checked per model at
# load time by `pad_unit_ok`; the run refuses to start if the unit is not exactly additive.
PAD_UNIT = " ."


@dataclass
class Gen:
    text: str
    prompt_tokens: int
    completion_tokens: int
    seconds: float
    cached: bool


class LocalLM:
    """Greedy MLX chat model with an on-disk prompt cache."""

    def __init__(self, model_id: str, cache_path: Path) -> None:
        from mlx_lm import load

        self.model_id = model_id
        self.model, self.tok = load(model_id)
        self.cache_path = cache_path
        self.cache: dict[str, dict[str, Any]] = {}
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        if cache_path.exists():
            for line in cache_path.read_text().splitlines():
                if line.strip():
                    row = json.loads(line)
                    self.cache[row["key"]] = row
        self.calls = 0
        self.cache_hits = 0

    def count(self, text: str) -> int:
        return len(self.tok.encode(text, add_special_tokens=False))

    def truncate(self, text: str, budget: int) -> str:
        ids = self.tok.encode(text, add_special_tokens=False)
        if len(ids) <= budget:
            return text
        cut = self.tok.decode(ids[:budget])
        while self.count(cut) > budget:  # decode/encode round trips can merge differently
            cut = cut[:-1]
        return cut

    def render(self, messages: list[dict[str, str]]) -> str:
        # Thinking is off for every model (Qwen3.5's template accepts the flag; others ignore it).
        try:
            return self.tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True,
                                                enable_thinking=False)
        except TypeError:
            return self.tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)

    def chat(self, messages: list[dict[str, str]], max_tokens: int) -> Gen:
        from mlx_lm import generate
        from mlx_lm.sample_utils import make_sampler

        prompt = self.render(messages)
        key = hashlib.sha256(json.dumps([self.model_id, prompt, max_tokens]).encode()).hexdigest()
        n_prompt = len(self.tok.encode(prompt, add_special_tokens=False))
        self.calls += 1
        if key in self.cache:
            self.cache_hits += 1
            row = self.cache[key]
            return Gen(row["text"], n_prompt, row["completion_tokens"], 0.0, True)
        t0 = time.perf_counter()
        text = generate(self.model, self.tok, prompt=prompt, max_tokens=max_tokens,
                        sampler=make_sampler(temp=0.0), verbose=False)
        dt = time.perf_counter() - t0
        n_out = self.count(text)
        row = {"key": key, "text": text, "completion_tokens": n_out, "seconds": round(dt, 3)}
        self.cache[key] = row
        with self.cache_path.open("a") as fh:
            fh.write(json.dumps(row) + "\n")
        return Gen(text, n_prompt, n_out, dt, False)


class ScriptedLM:
    """Model stand-in for self-tests: whitespace tokens, a callable decides each reply."""

    model_id = "scripted"

    def __init__(self, reply: Callable[[list[dict[str, str]], int], str]) -> None:
        self.reply = reply
        self.calls = 0
        self.cache_hits = 0

    def count(self, text: str) -> int:
        return len(text.split())

    def truncate(self, text: str, budget: int) -> str:
        words = text.split(" ")
        out: list[str] = []
        for w in words:
            if self.count(" ".join(out + [w])) > budget:
                break
            out.append(w)
        return " ".join(out)

    def render(self, messages: list[dict[str, str]]) -> str:
        return "\n".join(m["content"] for m in messages)

    def chat(self, messages: list[dict[str, str]], max_tokens: int) -> Gen:
        self.calls += 1
        text = self.reply(messages, max_tokens)
        return Gen(text, self.count(self.render(messages)), self.count(text), 0.0, False)


def pad_unit_ok(lm: Any) -> bool:
    if isinstance(lm, ScriptedLM):
        return True
    return all(lm.count(PAD_UNIT * k) == k for k in (1, 2, 7, 50))


def pad_to(lm: Any, text: str, budget: int) -> tuple[str, int, int]:
    """Return (text padded to exactly `budget` tokens, content tokens, pad tokens).

    Content over budget is truncated first. The pad is a separate line of one-token units, so
    the rendered block is token-matched across arms while the content is left unchanged.
    """
    text = lm.truncate(text, budget)
    content = lm.count(text)
    if content >= budget:
        return text, content, 0
    sep = "\n[spacer]"
    base = text + sep
    need = budget - lm.count(base)
    if need < 0:  # the separator itself does not fit; pad with bare units
        base, need = text, budget - content
    padded = base + PAD_UNIT * max(0, need)
    # Merges at the seam can shift the count by one; nudge until exact.
    for _ in range(8):
        n = lm.count(padded)
        if n == budget:
            break
        padded = padded[: -len(PAD_UNIT)] if n > budget else padded + PAD_UNIT
    return padded, content, lm.count(padded) - content


def extract_json_object(text: str) -> tuple[dict[str, Any] | None, str]:
    """First decodable JSON object in `text`, tolerating code fences and trailing prose."""
    dec = json.JSONDecoder()
    for m in re.finditer(r"\{", text):
        try:
            obj, _ = dec.raw_decode(text[m.start():])
        except json.JSONDecodeError:
            continue
        if isinstance(obj, dict):
            return obj, "ok"
    return None, "parse_error"


def bootstrap_mean(values_by_cluster: list[list[float]], reps: int = 4000, seed: int = 0) -> tuple[float, float, float]:
    """Mean of all values and a 95% percentile interval resampling whole clusters (episodes)."""
    clusters = [v for v in values_by_cluster if v]
    flat = [x for v in clusters for x in v]
    if not flat:
        return float("nan"), float("nan"), float("nan")
    rng = random.Random(seed)
    stats = []
    for _ in range(reps):
        pick = [clusters[rng.randrange(len(clusters))] for _ in clusters]
        vals = [x for v in pick for x in v]
        stats.append(sum(vals) / len(vals))
    stats.sort()
    return sum(flat) / len(flat), stats[int(0.025 * reps)], stats[int(0.975 * reps) - 1]


def bootstrap_paired_diff(a: dict[int, list[float]], b: dict[int, list[float]], reps: int = 4000,
                          seed: int = 0) -> tuple[float, float, float]:
    """Difference of pooled means (a - b), resampling seeds that both arms ran."""
    seeds = sorted(set(a) & set(b))
    if not seeds:
        return float("nan"), float("nan"), float("nan")

    def pooled(arm: dict[int, list[float]], pick: list[int]) -> float:
        vals = [x for s in pick for x in arm[s]]
        return sum(vals) / len(vals) if vals else float("nan")

    point = pooled(a, seeds) - pooled(b, seeds)
    rng = random.Random(seed)
    stats = []
    for _ in range(reps):
        pick = [seeds[rng.randrange(len(seeds))] for _ in seeds]
        stats.append(pooled(a, pick) - pooled(b, pick))
    stats.sort()
    return point, stats[int(0.025 * reps)], stats[int(0.975 * reps) - 1]


def sha(obj: Any) -> str:
    return hashlib.sha256(json.dumps(obj, sort_keys=True, ensure_ascii=False).encode()).hexdigest()[:16]
