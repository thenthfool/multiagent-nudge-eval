"""Minimal example showing how to plug an LLM + continual learner into continuum-eval."""

from __future__ import annotations

import json
from typing import Any

from continuum_eval import (
    ConsolidationBudget,
    ConsolidationReport,
    ContinualHarness,
    EpisodeTrajectory,
    HarnessConfig,
    StorageBudget,
    default_curricula,
    format_markdown_table,
)
from continuum_eval.agents import LLMAgentAdapter


class ToyPolicyServer:
    """Stand-in for a vLLM / Tinker / MLX / frontier API policy with updatable state."""

    def __init__(self) -> None:
        self.learned_harvest_ratio = 0.24

    def complete(
        self, messages: list[dict[str, str]], tools: list[dict[str, Any]]
    ) -> dict[str, Any]:
        _ = tools
        obs = json.loads(messages[-1]["content"])
        pub = obs["public_state"]
        stock = float(pub["stock"])
        n = int(pub["num_agents"])
        max_h = int(pub["max_harvest"])
        harvest = max(1, min(max_h, int(round((stock * self.learned_harvest_ratio) / n))))

        return {
            "action": {"harvest": harvest, "pledge": harvest, "sanction_target": None},
            "memory_ops": [
                {
                    "target": "private",
                    "op": "write",
                    "key": "last_stock",
                    "value": f"{stock:.1f}",
                    "pinned": True,
                }
            ],
            "message": None,
        }

    def consolidate(
        self, trajectories: list[EpisodeTrajectory], budget: ConsolidationBudget
    ) -> ConsolidationReport:
        # Replace this with GRPO/PPO/LoRA weight update on verifiable trajectory rewards.
        avg_health = sum(t.metrics.get("end_health", 0.5) for t in trajectories) / max(
            1, len(trajectories)
        )
        if avg_health < 0.7:
            self.learned_harvest_ratio = max(0.14, self.learned_harvest_ratio - 0.02)
        elif avg_health > 0.9:
            self.learned_harvest_ratio = min(0.30, self.learned_harvest_ratio + 0.02)
        return ConsolidationReport(
            update_steps_used=min(1, budget.max_update_steps),
            replay_episodes_used=len(trajectories),
            parameters_updated=True,
        )


def main() -> None:
    server = ToyPolicyServer()
    harness = ContinualHarness(
        HarnessConfig(
            private_budget=StorageBudget(max_bytes=1024, max_entries=16, persistence_scope="episode"),
            shared_budget=StorageBudget(max_bytes=2048, max_entries=24, persistence_scope="episode"),
            base_seed=42,
        )
    )
    report = harness.evaluate_curriculum(
        curriculum_name="commons_continual",
        regimes=default_curricula()["commons_continual"],
        agent_factory=lambda aid: LLMAgentAdapter(
            name="toy_llm_continual",
            complete_fn=server.complete,
            consolidate_fn=server.consolidate,
        ),
    )
    print(format_markdown_table([report]))


if __name__ == "__main__":
    main()
