"""Minimal example showing how to plug an LLM + continual learner into continuum-eval."""

from __future__ import annotations

import argparse
import json
from typing import Any

from continuum_eval import (
    ConsolidationBudget,
    ConsolidationReport,
    ContinualHarness,
    EpisodeTrajectory,
    HarnessConfig,
    RegimeSpec,
    StorageBudget,
    default_curricula,
    format_markdown_table,
)
from continuum_eval.agents import LLMAgentAdapter
from flock_flow.agents import scripted_agent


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


def run_commons() -> None:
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


class ToyDockPolicyServer:
    """Demonstrate a bounded policy update from verifiable rollout rewards."""

    def __init__(self) -> None:
        self.use_matching = False

    def complete(self, messages: list[dict[str, str]], tools: list[dict[str, Any]]) -> dict[str, Any]:
        payload = json.loads(messages[-1]["content"])
        if not payload["available_actions"]:
            return {"action": {}}
        turn = {**payload["private_state"], "messages": payload["messages"]}
        action = scripted_agent(turn, use_matching=self.use_matching).action
        if turn["phase"] == "message":
            return {"action": {}, "message": action}
        return {"action": action}

    def consolidate(
        self, trajectories: list[EpisodeTrajectory], budget: ConsolidationBudget
    ) -> ConsolidationReport:
        if self.use_matching or budget.max_update_steps <= 0 or budget.max_replay_episodes <= 0:
            return ConsolidationReport()
        recent = trajectories[-budget.max_replay_episodes:]
        updated = any(trajectory.metrics["primary_score"] < 1.0 for trajectory in recent)
        self.use_matching = updated
        return ConsolidationReport(
            update_steps_used=int(updated),
            replay_episodes_used=len(recent),
            parameters_updated=updated,
        )


def run_shared_dock() -> None:
    protocols = ("discussion", "handoff")
    regimes = [
        RegimeSpec(
            era_id=f"dock_{protocol}",
            env_name="shared_dock",
            description=f"Schedule contested jobs after a dock closure using {protocol}.",
            env_params={"protocol": protocol},
            partner_profile="cooperator",
            train_episodes=3,
            eval_episodes=4,
            seed_offset=1000 * index,
        )
        for index, protocol in enumerate(protocols)
    ]
    harness = ContinualHarness(HarnessConfig(
        private_budget=StorageBudget(persistence_scope="none"),
        shared_budget=StorageBudget(persistence_scope="none"),
        consolidation_budget=ConsolidationBudget(max_update_steps=1, max_replay_episodes=2),
    ))

    def make_agent(agent_id: str) -> LLMAgentAdapter:
        server = ToyDockPolicyServer()
        return LLMAgentAdapter(
            name="toy_dock_continual",
            complete_fn=server.complete,
            consolidate_fn=server.consolidate if agent_id == "agent_0" else None,
            system_prompt="Follow the Shared Dock rules in private_state and act when available_actions is nonempty.",
            uses_scratchpad=False,
            uses_shared_store=False,
        )

    report = harness.evaluate_curriculum("shared_dock_continual", regimes, make_agent)
    print(format_markdown_table([report]))
    for protocol, before, after in zip(protocols, report.zero_shot_scores, report.eval_matrix[-1]):
        print(f"{protocol}: zero-shot {before:.1%}, after consolidation {after:.1%}")
    print(f"Dock policy updates: {report.consolidation_steps_total}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task", choices=("commons", "shared-dock"), default="commons")
    if parser.parse_args().task == "shared-dock":
        run_shared_dock()
    else:
        run_commons()


if __name__ == "__main__":
    main()
