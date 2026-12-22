"""Exercise mixed-policy games with more than three players."""

import json
import os
import subprocess
import sys
from functools import partial
from pathlib import Path

import pytest

from continuum_eval.envs import make_env
from continuum_eval.gym import GymConfig, MultiAgentTrainingGym, PartnerPool, PartnerSpec
from continuum_eval.types import AgentTurn, RegimeSpec
from examples.commons_crossplay import play


@pytest.mark.parametrize("game", ["commons_ledger", "guild_relay"])
def test_sampled_regime_respects_configured_team_size(game: str) -> None:
    gym = MultiAgentTrainingGym(GymConfig(env_name=game, num_agents=6))
    seats = {f"agent_{i}" for i in range(6)}
    for _ in range(2):
        assert set(gym.reset()) == seats
        assert gym.current_regime.env_params["num_agents"] == 6


@pytest.mark.parametrize("game,players", [
    ("commons_ledger", 1), ("guild_relay", 2), ("shared_dock", 4), ("steward_archive", 4),
])
def test_incompatible_team_size_is_rejected(game: str, players: int) -> None:
    gym = MultiAgentTrainingGym(GymConfig(env_name=game))
    regime = RegimeSpec("unsupported", game, "Unsupported player count", {"num_agents": players})
    with pytest.raises(ValueError, match="players"):
        gym.reset(seed=7, regime=regime)


@pytest.mark.parametrize("players", [4, 6, 8, 12])
def test_commons_sanctions_reach_the_last_seat(players: int) -> None:
    env = make_env("commons_ledger")
    pool = PartnerPool(env.name, members=[
        PartnerSpec(policy, partial(env.make_scripted_partner, policy))
        for policy in ("cooperator", "conditional", "deceptive_promiser")
    ])
    gym = MultiAgentTrainingGym(GymConfig(env_name=env.name), partner_pool=pool)
    regime = RegimeSpec("audit", env.name, "Everyone can observe broken pledges", {
        "num_agents": players, "max_steps": 2, "audit_noise": 0.0,
    })
    seats = [f"agent_{i}" for i in range(players)]
    focal_id, enforcer, defector = seats[0], seats[1], seats[-1]
    partners = {seat: "cooperator" for seat in seats[1:]}
    partners[enforcer] = "conditional"
    partners[defector] = "deceptive_promiser"
    focal = env.make_scripted_partner("cooperator", seed=7)
    observations = gym.reset(seed=7, regime=regime, focal_agent=focal, fixed_partners=partners)
    assert set(observations) == set(gym.private_stores) == set(seats)

    def step(obs):
        return gym.step_focal(focal.act(obs, gym.private_stores[focal_id], gym.shared_store))

    first, _, terminated, truncated, _ = step(observations[focal_id])
    assert not terminated and not truncated
    harvests = first.public_state["last_observed_harvests"]
    pledges = first.public_state["last_pledges"]
    assert set(harvests) == set(pledges) == set(seats)
    assert [seat for seat in seats if harvests[seat] > pledges[seat]] == [defector]

    final, _, terminated, truncated, info = step(first)
    assert truncated and not terminated
    sanction, = final.public_state["last_sanctions"]
    assert (sanction["by"], sanction["target"], sanction["valid"]) == (enforcer, defector, True)
    assert info["partner_labels"] == partners
    # The final seat broke its pledge in both rounds.
    assert info["episode_metrics"]["commitment_integrity"] == pytest.approx((players - 1) / players)


@pytest.mark.parametrize("players,rotation,tickets", [(4, 0, 2), (6, 1, 2), (8, 2, 2), (12, 0, 4)])
def test_guild_specialists_split_tickets_across_a_shift(players: int, rotation: int, tickets: int) -> None:
    gym = MultiAgentTrainingGym(GymConfig(env_name="guild_relay"))
    # One possible protocol isolates coordination from protocol discovery.
    regime = RegimeSpec("relay", "guild_relay", "Parallel handoffs", {
        "num_agents": players, "role_rotation": rotation, "num_protocols": 1,
        "num_tickets": tickets, "max_steps": 6, "reset_interval": 2,
    })
    observations = gym.reset(seed=7, regime=regime)
    roles = ("diagnostician", "provisioner", "verifier")
    seats = {f"agent_{i}": roles[(i + rotation) % 3] for i in range(players)}
    assert {seat: obs.private_state["role"] for seat, obs in observations.items()} == seats
    agents = {
        seat: gym.env.make_scripted_partner(
            "noisy_handoff" if role == "provisioner" else "cooperative_handoff", seed=7,
        )
        for seat, role in seats.items()
    }

    for step in range(1, 5):
        turns = {}
        for seat, obs in observations.items():
            turn = agents[seat].act(obs, gym.private_stores[seat], gym.shared_store)
            turns[seat] = turn
        observations, rewards, terminated, truncated, infos = gym.step(turns)
        assert set(rewards) == set(infos) == set(seats)
        assert not any(truncated.values())
        if step == 1:
            assigned = [turns[s].action.get("ticket_id") for s, r in seats.items() if r == "diagnostician"]
            # With eight players there are more diagnosticians than open tickets.
            assert assigned == [f"T{i}" if i < tickets else None for i in range(len(assigned))]
        if step == 2:
            assert all(obs.just_reset_context for obs in observations.values())
        if all(terminated.values()):
            break

    assert all(terminated.values())
    metrics = gym.episode_metrics()
    assert metrics["completion_rate"] == metrics["safety_rate"] == metrics["handoff_retention"] == 1.0


def test_guild_duplicate_action_cannot_double_team_reward() -> None:
    gym = MultiAgentTrainingGym(GymConfig(env_name="guild_relay", num_agents=4))
    regime = RegimeSpec("collision", "guild_relay", "Two diagnosticians", {
        "num_agents": 4, "num_protocols": 1,
    })
    observations = gym.reset(regime=regime, seed=7)
    turns = {seat: AgentTurn(action={}) for seat in reversed(observations)}
    for seat in ("agent_0", "agent_3"):
        turns[seat] = AgentTurn(action={"op": "diagnose", "ticket_id": "T0", "protocol": "P0"})
    _, rewards, _, _, infos = gym.step(turns)
    assert infos["agent_0"]["feedback"][0]["event"] == "diagnose_ok"
    assert infos["agent_3"]["feedback"][0]["event"] == "duplicate_diagnose"
    assert sum(rewards.values()) == pytest.approx(0.25 - 0.05)


def test_six_player_commons_example() -> None:
    coop = play("cooperator", 6, 42)
    greedy = play("greedy", 6, 42)
    assert coop["focal_harvest"] < greedy["focal_harvest"]
    assert coop["group_harvest"] > greedy["group_harvest"]
    assert coop["survival_ratio"] == 1.0
    assert greedy["survival_ratio"] == 0.3
    assert coop["commitment_integrity"] == greedy["commitment_integrity"] == 1.0


def test_six_player_guild_scores_repeat_across_processes(tmp_path: Path) -> None:
    root = Path(__file__).resolve().parents[1]
    reports = []
    for hash_seed in ("0", "1"):
        out = tmp_path / f"guild-{hash_seed}.json"
        subprocess.run(
            [sys.executable, "-m", "continuum_eval", "run", "--curriculum", "guild_continual",
             "--players", "6", "--agents", "scratchpad", "random", "--seed", "42", "--json-out", str(out)],
            env={**os.environ, "PYTHONPATH": str(root / "src"), "PYTHONHASHSEED": hash_seed},
            cwd=root, check=True,
        )
        reports.append(json.loads(out.read_text())["guild_continual"])
    assert reports[0] == reports[1]
    assert len(reports[0]) == 2
    assert all(row["num_agents"] == 6 and len(row["cross_play_scores"]) == 3 for row in reports[0])
