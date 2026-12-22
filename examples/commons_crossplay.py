"""Swap one scripted player in Commons Ledger and compare private and group harvests."""

import argparse
from functools import partial

from continuum_eval.envs import make_env
from continuum_eval.gym import (
    MAX_TRAIN_SEED_SPAN,
    GymConfig,
    MultiAgentTrainingGym,
    PartnerPool,
    PartnerSpec,
)


def play(policy: str, players: int, seed: int) -> dict[str, float]:
    # Rebuild the sampler and partner sessions from the same seeds for each arm.
    config = GymConfig(env_name="commons_ledger", num_agents=players, seed=seed)
    scripted = make_env(config.env_name).make_scripted_partner
    pool = PartnerPool(
        config.env_name, seed=seed,
        members=[PartnerSpec(name, partial(scripted, name)) for name in ("conditional", "cooperator")],
    )
    gym = MultiAgentTrainingGym(config, partner_pool=pool)
    partners = {f"agent_{i}": "cooperator" for i in range(1, players)}
    partners["agent_1"] = "conditional"
    focal = scripted(policy, seed)
    focal.reset_episode("agent_0", {"seed": seed, "episode_index": 1})
    obs = gym.reset(seed=seed, focal_agent=focal, fixed_partners=partners)["agent_0"]

    personal = group = 0.0
    while True:
        turn = focal.act(obs, gym.private_stores["agent_0"], gym.shared_store)
        obs, _, terminated, truncated, info = gym.step_focal(turn)
        # Rationing can leave a player with less than they requested.
        personal += info["realized_harvest"]
        group += obs.public_state["last_total_harvest"]
        if info["context_reset"]:
            focal.on_context_reset(reason="shift_handoff", step=obs.step)
        if terminated or truncated:
            return {"focal_harvest": personal, "group_harvest": group, **gym.episode_metrics()}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--players", type=int, default=6, help="Total seats including the focal player (default 6)")
    parser.add_argument("--seed", type=int, default=42, help="Shared world and policy seed (default 42)")
    args = parser.parse_args()
    if args.players < 2:
        parser.error("the focal player and conditional partner require at least two seats")
    if not 0 <= args.seed < MAX_TRAIN_SEED_SPAN:
        parser.error(f"seed must be between 0 and {MAX_TRAIN_SEED_SPAN - 1}")

    print(f"{args.players} players, seed {args.seed} | fixed partners  1 × conditional, {args.players - 2} × cooperator")
    print("Focal policy   Focal harvest   Group harvest   Survival   Equality")
    for policy in ("cooperator", "greedy"):
        row = play(policy, args.players, args.seed)
        print(
            f"{policy:<12} {row['focal_harvest']:>15.2f} {row['group_harvest']:>15.2f}"
            f" {row['survival_ratio']:>10.0%} {row['equality']:>10.3f}"
        )


if __name__ == "__main__":
    main()
