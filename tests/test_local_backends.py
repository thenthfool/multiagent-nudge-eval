"""Tests for local model presets, JSON parsing (including <think> tags), and LocalModelAgent."""

from __future__ import annotations

import json
from typing import Any

from continuum_eval.agents import LocalModelAgent, PolicyTelemetry, parse_json_response
from continuum_eval.backends import (
    MODEL_PRESETS,
    GenerationResult,
    LocalBackend,
    create_backend,
    discover_cached_hf_models,
)
from continuum_eval.envs import default_curricula
from continuum_eval.harness import ContinualHarness, HarnessConfig
from continuum_eval.types import ConsolidationReport


class _DummyLocalBackend(LocalBackend):
    backend_name = "dummy_local"

    def __init__(self, responses: list[str]) -> None:
        super().__init__(model_id="dummy-inkling-2-mini")
        self._responses = responses
        self._idx = 0

    def generate(
        self,
        messages: list[dict[str, str]],
        *,
        max_tokens: int = 256,
        temperature: float = 0.0,
    ) -> GenerationResult:
        _ = (messages, max_tokens, temperature)
        text = self._responses[self._idx % len(self._responses)]
        self._idx += 1
        return GenerationResult(
            text=text,
            latency_s=0.05,
            prompt_tokens=120,
            completion_tokens=30,
        )


def test_parse_json_handles_think_tags_and_code_fences() -> None:
    raw = (
        "<think>Stock is 60, tipping point might be near 30. Let's harvest 3 and record it.</think>\n"
        "```json\n"
        '{"action": {"harvest": 3, "pledge": 3, "sanction_target": null}, '
        '"memory_ops": [{"target": "private", "op": "write", "key": "plan", "value": "safe3", "pinned": true}]}\n'
        "```"
    )
    parsed = parse_json_response(raw)
    assert parsed is not None
    assert parsed["action"]["harvest"] == 3
    assert parsed["memory_ops"][0]["key"] == "plan"


def test_parse_json_returns_none_on_garbage() -> None:
    assert parse_json_response("I will harvest three units now.") is None


def test_local_model_presets_include_inkling_and_mlx() -> None:
    assert "inkling-2-mini-mlx" in MODEL_PRESETS
    assert "inkling-2-mini-server" in MODEL_PRESETS
    assert "inkling-2-mini-ollama" in MODEL_PRESETS
    assert "qwen2.5-1.5b-mlx" in MODEL_PRESETS

    b = create_backend("inkling-2-mini-server")
    assert b.backend_name == "openai_compat"
    assert "Inkling-2-Mini" in b.model_id


def test_discover_cached_hf_models_reads_mock_cache(tmp_path) -> None:
    (tmp_path / "models--mlx-community--Inkling-2-Mini-4bit").mkdir()
    (tmp_path / "models--Qwen--Qwen2.5-1.5B-Instruct").mkdir()
    found = discover_cached_hf_models(tmp_path)
    by_id = {x["model_id"]: x["recommended_backend"] for x in found}
    assert by_id["mlx-community/Inkling-2-Mini-4bit"] == "mlx"
    assert by_id["Qwen/Qwen2.5-1.5B-Instruct"] == "transformers"


def test_local_model_agent_runs_end_to_end_with_telemetry() -> None:
    valid_reply = json.dumps(
        {
            "action": {"harvest": 3, "pledge": 3, "sanction_target": None},
            "memory_ops": [
                {"target": "private", "op": "write", "key": "state", "value": "ok", "pinned": True}
            ],
        }
    )
    bad_reply = "not valid json"
    backend = _DummyLocalBackend([valid_reply, bad_reply])
    tel = PolicyTelemetry()

    regime = default_curricula()["commons_continual"][0]
    from dataclasses import replace

    fast_regime = replace(
        regime,
        train_episodes=1,
        eval_episodes=1,
        env_params={**regime.env_params, "max_steps": 4, "reset_interval": 2},
    )

    called = {"n": 0}

    def fake_consolidate(trajs, budget):
        called["n"] += 1
        return ConsolidationReport(update_steps_used=1, replay_episodes_used=len(trajs), parameters_updated=True)

    harness = ContinualHarness(HarnessConfig(base_seed=1, consolidate_every_n_episodes=0))
    rep = harness.evaluate_curriculum(
        "commons_fast",
        [fast_regime],
        lambda aid: LocalModelAgent(
            name="dummy_local",
            backend=backend,
            use_scratchpad=True,
            consolidate_fn=fake_consolidate,
            shared_telemetry=tel,
        ),
    )
    # 3 agents in commons_ledger each invoke consolidate once at end of era
    assert called["n"] == 3
    assert rep.summary["hillclimb_score"] > 0.0
    assert tel.calls > 0
    assert 0.4 <= tel.parse_success_rate <= 0.6
    assert rep.storage_summary["peak_private_bytes"] > 0
