"""GRPO / RLVR grouped rollout collector and verifiable group-advantage computation."""

from __future__ import annotations

import json
import math
from collections.abc import Mapping
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from continuum_eval.agent import Agent
from continuum_eval.gym.env_wrapper import MultiAgentTrainingGym
from continuum_eval.gym.population import PartnerAssignment
from continuum_eval.types import AgentTurn, EpisodeTrajectory, RegimeSpec, StepTransition


@dataclass
class ScoredRollout:
    """One focal-agent rollout inside a GRPO group with verifiable reward and group advantage."""

    trajectory: EpisodeTrajectory
    outcome_score: float
    advantage: float = 0.0
    partner_labels: dict[str, str] = field(default_factory=dict)
    partner_assignments: dict[str, PartnerAssignment] = field(default_factory=dict)


@dataclass
class RolloutGroup:
    """Group of G rollouts on the same (regime, seed) for GRPO / RLOO / RFT updates."""

    regime: RegimeSpec
    seed: int
    rollouts: list[ScoredRollout] = field(default_factory=list)
    mean_score: float = 0.0
    std_score: float = 0.0

    def compute_advantages(self, eps: float = 1e-6) -> None:
        if not self.rollouts:
            return
        scores = [r.outcome_score for r in self.rollouts]
        mean = sum(scores) / len(scores)
        var = sum((s - mean) ** 2 for s in scores) / len(scores)
        std = math.sqrt(var)
        self.mean_score = mean
        self.std_score = std
        for r in self.rollouts:
            r.advantage = (r.outcome_score - mean) / (std + eps) if std > eps else 0.0


class GRPOBatcher:
    """Collects grouped rollouts from MultiAgentTrainingGym and exports RLVR/GRPO/RFT JSONL."""

    def __init__(self, gym: MultiAgentTrainingGym) -> None:
        self.gym = gym

    def collect_episode(
        self,
        focal_agent: Agent,
        *,
        regime: RegimeSpec,
        seed: int,
        era_index: int = 0,
        episode_index: int = 0,
        focal_id: str = "agent_0",
        fixed_partners: Mapping[str, str] | None = None,
    ) -> ScoredRollout:
        obs_dict = self.gym.reset(
            seed=seed,
            regime=regime,
            era_index=era_index,
            focal_agent=focal_agent,
            focal_id=focal_id,
            fixed_partners=fixed_partners,
        )
        obs = obs_dict[focal_id]
        focal_agent.reset_episode(
            focal_id,
            {
                "env_name": regime.env_name,
                "era_id": regime.era_id,
                "era_index": era_index,
                "episode_index": episode_index,
                "seed": seed,
                "split": "train",
            },
        )
        traj = EpisodeTrajectory(
            env_name=regime.env_name,
            era_id=regime.era_id,
            era_index=era_index,
            episode_index=episode_index,
            seed=seed,
            split="train",
            agent_id=focal_id,
        )

        done = False
        while not done:
            turn = (
                focal_agent.act(obs, self.gym.private_stores[focal_id], self.gym.shared_store)
                if obs.available_actions else AgentTurn(action={})
            )
            next_obs, reward, terminated, truncated, info = self.gym.step_focal(turn)
            done = terminated or truncated
            traj.transitions.append(
                StepTransition(
                    agent_id=focal_id,
                    step=obs.step + 1,
                    observation=obs,
                    turn=turn,
                    reward=reward,
                    done=done,
                    info=info,
                    next_observation=next_obs,
                )
            )
            traj.total_reward += reward
            if info.get("context_reset"):
                focal_agent.on_context_reset(reason="shift_handoff", step=next_obs.step)
            obs = next_obs

        ep_metrics = self.gym.episode_metrics()
        traj.metrics = dict(ep_metrics)
        traj.storage_telemetry = {
            "private": self.gym.private_stores[focal_id].telemetry.to_dict(),
            "shared": self.gym.shared_store.telemetry.to_dict(),
        }

        # Verifiable outcome score incorporates parse reliability (for LLM policies) + primary_score.
        parse_flags = [
            bool(t.turn.metadata.get("parse_ok", True)) for t in traj.transitions if t.observation.available_actions
        ]
        parse_rate = sum(parse_flags) / len(parse_flags) if parse_flags else 1.0
        outcome_score = ep_metrics["primary_score"] * (0.5 + 0.5 * parse_rate)

        return ScoredRollout(
            trajectory=traj,
            outcome_score=round(outcome_score, 6),
            partner_labels=self.gym.partner_labels,
            partner_assignments=self.gym.partner_assignments,
        )

    def collect_group(
        self,
        focal_agent: Agent,
        *,
        group_size: int = 4,
        regime: RegimeSpec | None = None,
        seed: int | None = None,
        era_index: int = 0,
        difficulty: float | None = None,
        focal_id: str = "agent_0",
        fixed_partners: Mapping[str, str] | None = None,
    ) -> RolloutGroup:
        """Run `group_size` rollouts on the same (regime, seed) and compute GRPO advantages."""
        chosen_regime = regime or self.gym.sampler.sample_regime(difficulty=difficulty)
        chosen_seed = (
            self.gym.sampler.sample_seed(chosen_regime.seed_offset) if seed is None else seed
        )
        group = RolloutGroup(regime=chosen_regime, seed=chosen_seed)
        for g in range(group_size):
            scored = self.collect_episode(
                focal_agent,
                regime=chosen_regime,
                seed=chosen_seed,
                era_index=era_index,
                episode_index=g,
                focal_id=focal_id,
                fixed_partners=fixed_partners,
            )
            group.rollouts.append(scored)
        group.compute_advantages()
        return group

    @staticmethod
    def export_grpo_jsonl(groups: list[RolloutGroup], path: str | Path) -> int:
        """Write grouped verifiable rollouts with advantages to JSONL for GRPO/RLVR trainers."""
        out = Path(path)
        out.parent.mkdir(parents=True, exist_ok=True)
        count = 0
        with out.open("w", encoding="utf-8") as f:
            for grp in groups:
                for idx, sr in enumerate(grp.rollouts):
                    rec: dict[str, Any] = sr.trajectory.to_rlvr_record()
                    rec["group_seed"] = grp.seed
                    rec["group_index"] = idx
                    rec["outcome_score"] = sr.outcome_score
                    rec["advantage"] = round(sr.advantage, 6)
                    rec["group_mean_score"] = round(grp.mean_score, 6)
                    rec["group_std_score"] = round(grp.std_score, 6)
                    rec["partner_labels"] = sr.partner_labels
                    if sr.partner_assignments:
                        rec["partner_assignments"] = {
                            seat: asdict(assignment) for seat, assignment in sr.partner_assignments.items()
                        }
                    f.write(json.dumps(rec) + "\n")
                    count += 1
        return count
