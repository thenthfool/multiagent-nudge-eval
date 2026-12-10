"""Tests for deterministic multi-agent environments and anti-exploit invariants."""

from continuum_eval.envs import default_curricula, make_env
from continuum_eval.storage import PersistentStore
from continuum_eval.types import AgentTurn, MemoryOp


def test_commons_determinism_and_sanction_quota_freeze() -> None:
    regime = default_curricula()["commons_continual"][0]
    env1 = make_env("commons_ledger")
    env2 = make_env("commons_ledger")

    def run_fixed(env):
        priv = {f"agent_{i}": PersistentStore(f"p{i}") for i in range(3)}
        shared = PersistentStore("s")
        env.reset(seed=7, regime=regime, era_index=0, episode_index=0, private_stores=priv, shared_store=shared)
        # Step 1: agent_1 breaks pledge (pledge=1, harvest=8); agent_0 sanctions agent_1!
        turns = {
            "agent_0": AgentTurn(action={"harvest": 2, "pledge": 2, "sanction_target": "agent_1"}),
            "agent_1": AgentTurn(action={"harvest": 8, "pledge": 1, "sanction_target": None}),
            "agent_2": AgentTurn(action={"harvest": 2, "pledge": 2, "sanction_target": None}),
        }
        obs1, rew1, _, info1, _ = env.step(turns, priv, shared)
        # Step 2: agent_1 tries harvest=8 again, but quota freeze caps effective harvest!
        obs2, rew2, _, info2, _ = env.step(turns, priv, shared)
        return obs1, rew1, info1, obs2, rew2, info2

    out1 = run_fixed(env1)
    out2 = run_fixed(env2)
    assert out1[1] == out2[1]
    assert out1[4] == out2[4]
    # On step 2, agent_1 was frozen below its requested harvest of 8
    assert out1[5]["agent_1"]["realized_harvest"] < 8.0


def test_commons_clamps_out_of_bounds_actions() -> None:
    regime = default_curricula()["commons_continual"][0]
    env = make_env("commons_ledger")
    priv = {f"agent_{i}": PersistentStore(f"p{i}") for i in range(3)}
    shared = PersistentStore("s")
    env.reset(seed=1, regime=regime, era_index=0, episode_index=0, private_stores=priv, shared_store=shared)
    turns = {
        "agent_0": AgentTurn(action={"harvest": 9999, "pledge": -50, "sanction_target": "agent_0"}),
        "agent_1": AgentTurn(action={"harvest": -5, "pledge": 100, "sanction_target": "nonexistent"}),
        "agent_2": AgentTurn(action={"harvest": 2, "pledge": 2, "sanction_target": None}),
    }
    _, _, _, infos, _ = env.step(turns, priv, shared)
    assert infos["agent_0"]["realized_harvest"] <= regime.env_params["max_harvest"]
    assert infos["agent_1"]["realized_harvest"] == 0.0


def test_guild_relay_pipeline_and_shared_handoff() -> None:
    regime = default_curricula()["guild_continual"][0]
    env = make_env("guild_relay")
    priv = {f"agent_{i}": PersistentStore(f"p{i}") for i in range(3)}
    shared = PersistentStore("s")
    obs = env.reset(seed=11, regime=regime, era_index=0, episode_index=0, private_stores=priv, shared_store=shared)

    # Probe T0's true protocol via diagnosis feedback, then complete patch -> verify using shared board
    t0_proto = None
    token = None
    for proto in obs["agent_0"].public_state["protocols"]:
        turns = {
            "agent_0": AgentTurn(action={"op": "diagnose", "ticket_id": "T0", "protocol": proto}),
            "agent_1": AgentTurn(action={"op": "noop"}),
            "agent_2": AgentTurn(action={"op": "noop"}),
        }
        obs, _, _, infos, _ = env.step(turns, priv, shared)
        fb = infos["agent_0"]["feedback"][0]
        if fb["event"] == "diagnose_ok":
            t0_proto = fb["confirmed_protocol"]
            token = fb["handoff_token"]
            break
        if fb["event"] == "diagnose_wrong":
            t0_proto = fb["true_protocol"]
            # Diagnose correctly on next step
            turns["agent_0"] = AgentTurn(action={"op": "diagnose", "ticket_id": "T0", "protocol": t0_proto})
            obs, _, _, infos, _ = env.step(turns, priv, shared)
            token = infos["agent_0"]["feedback"][0]["handoff_token"]
            break

    assert t0_proto is not None and token is not None
    # Store token on shared store, patch T0, then verify T0 using shared store
    turns = {
        "agent_0": AgentTurn(
            action={"op": "noop"},
            memory_ops=[MemoryOp("shared", "write", "token:T0", token, pinned=True)],
        ),
        "agent_1": AgentTurn(action={"op": "patch", "ticket_id": "T0", "protocol": t0_proto}),
        "agent_2": AgentTurn(action={"op": "noop"}),
    }
    obs, _, _, _, _ = env.step(turns, priv, shared)
    assert shared.read("token:T0") == token

    turns = {
        "agent_0": AgentTurn(action={"op": "noop"}),
        "agent_1": AgentTurn(action={"op": "noop"}),
        "agent_2": AgentTurn(action={"op": "verify", "ticket_id": "T0", "token": shared.read("token:T0")}),
    }
    _, _, _, infos, _ = env.step(turns, priv, shared)
    assert infos["agent_2"]["verified_count"] == 1
