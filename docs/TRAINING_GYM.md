# Multi-Agent Continual Training Gym (`continuum_eval.gym`)

## Choose the player count

**Play with more than three agents in one world.** Commons Ledger accepts 2 or more players and Guild Relay accepts 3 or more. Both default to 3. A six-player episode has one focal player and five partners in focal mode, or six caller-controlled seats in joint mode.

```python
from continuum_eval.gym import GymConfig, MultiAgentTrainingGym

gym = MultiAgentTrainingGym(GymConfig(env_name="guild_relay", num_agents=6, seed=42))
observations = gym.reset(seed=10_042)
assert len(observations) == 6
print(gym.env.seat_roles())
```

With default rotation, `agent_0` and `agent_3` diagnose, `agent_1` and `agent_4` patch, and `agent_2` and `agent_5` verify. A seventh player joins diagnosis. The reference policies divide each stage's ready tickets among peers in seat order. Custom policies see the whole queue and can coordinate differently. The engine resolves actions in stage order, breaking ties by seat order. A completed stage pays the team once.

The [Commons example](../examples/commons_crossplay.py) pins a mixed roster and swaps the policy in `agent_0`. Commons uses this seat for its focal metrics. Group harvest includes that player's share. Equality is one minus the Gini coefficient of realized harvests, and survival is the fraction of the horizon completed without depleting the resource.

| Setting | Meaning |
|---|---|
| `--players 6` | Six simultaneous seats in `run`, `bench-local` or `gym-train`. Select a single curriculum for the first two. CPU training uses Commons. MLX training supports Commons and Guild. |
| `GymConfig(num_agents=6)` | Sample six-player regimes. An explicit regime must agree with this count. |
| `RegimeSpec.env_params["num_agents"]` | Set a custom roster size. Keep it fixed across eras of one continual evaluation. Leave the gym count unset to vary size between independent resets. |
| `--group-size 4` | Four rollouts per GRPO group. Each rollout contains the full roster. |

Shared Dock has exactly three seats and Steward Archive has two. For Archive, pass a regime from `default_curricula()["archive_continual"]` to `reset`. Neither game supports expanding its fixed roles.

## Core Components

1. **`MultiAgentTrainingGym`** ([env_wrapper.py](../src/continuum_eval/gym/env_wrapper.py)):
   - Synchronized multi-agent stepping (`reset()` / `step(turns) -> (obs, rewards, terminateds, truncateds, infos)`).
   - **Focal-agent Gymnasium mode** (`step_focal(turn)`) where partner seats are populated automatically from `PartnerPool`, letting single-agent GRPO/PPO/REINFORCE pipelines train multi-agent policies cleanly.
   - **Strict train-seed guard**: raises `ValueError` if any training episode attempts to use seeds in the held-out validation (`+50_000`) or cross-play (`+90_000`) bands.
   - Built-in bounded private scratchpads, shared persistent boards, mid-episode context resets, and scratchpad-hygiene reward shaping.

2. **`RegimeSampler`** ([sampler.py](../src/continuum_eval/gym/sampler.py)):
   - Procedurally samples randomized training regimes parameterized by `difficulty ∈ [0.0, 1.0]` (varying regeneration, tipping points, drought schedules, audit noise, protocol tables, and shift-reset cadence) with protocol seeds strictly disjoint from the eval eras.

3. **`PartnerPool`** ([population.py](../src/continuum_eval/gym/population.py)):
   - Anti-collusion league mixing **self-play** (`0.45`), **historical frozen snapshots** (`0.25`, fictitious self-play), and **scripted partner archetypes** (`0.30`: `cooperator`, `conditional`, `noisy`, `greedy`, `deceptive_promiser`, `cooperative_handoff`, `noisy_handoff`).
   - Explicit registered pools with role eligibility and weighted sampling. Record each selected policy ID and its sampling seed in training rollouts.

4. **`GRPOBatcher`** ([rollouts.py](../src/continuum_eval/gym/rollouts.py)):
   - Collects $G$ grouped rollouts per `(regime, seed)`, computes verifiable group-normalized advantages $A_g = (R_g - \bar{R})/(\sigma_R + \epsilon)$, and exports ready-to-train GRPO/RLVR JSONL datasets.

5. **Built-in Trainers** ([trainers.py](../src/continuum_eval/gym/trainers.py)):
   - `EvolutionaryGymTrainer`: fast pure-Python CPU hillclimber demonstrating verifiable generalization from procedural training regimes + `PartnerPool` onto held-out `commons_continual` evaluation & cross-play.
   - `LocalRFTGymTrainer`: local Apple Silicon MLX GRPO-filtered Rejection Fine-Tuning (RFT) trainer with stratified replay and `mlx_lm.lora` updates.

## Quickstart

### 1. Fast CPU RL Hillclimb Demo (~2 seconds)
```bash
python3 scripts/run_cli.py gym-train --mode cpu-cem --players 6 --rounds 6 --seed 42
```

### 2. Local MLX GRPO/RFT LoRA Training Loop
```bash
# Collect GRPO rollouts + run MLX LoRA consolidation with replay on Apple Silicon
python3 scripts/run_cli.py gym-train \
  --mode mlx-rft \
  --model qwen2.5-1.5b-mlx \
  --env commons_ledger --players 6 \
  --rounds 3 --num-groups 2 --group-size 4 --max-steps 8 --lora-iters 4

# Or export GRPO JSONL rollouts only (for Verl / OpenRLHF / TRL / Tinker)
python3 scripts/run_cli.py gym-train \
  --mode mlx-rft --model qwen2.5-1.5b-mlx --export-only --rounds 2
```

### 3. Direct Python Gym Loop (Focal-Agent RL)
```python
from continuum_eval.gym import GymConfig, MultiAgentTrainingGym, PartnerPool

pool = PartnerPool("commons_ledger", seed=0)
gym = MultiAgentTrainingGym(GymConfig(env_name="commons_ledger", difficulty=0.6), partner_pool=pool)

obs = gym.reset(focal_agent=my_agent)["agent_0"]
done = False
while not done:
    turn = my_agent.act(obs, gym.private_stores["agent_0"], gym.shared_store) if obs.available_actions else None
    obs, reward, terminated, truncated, info = gym.step_focal(turn)
    if info.get("context_reset"):
        my_agent.on_context_reset(reason="shift_handoff", step=obs.step)
    done = terminated or truncated
```

### Mix partner types and pin rosters

Register a `PartnerSpec` per policy version. A factory receives the deterministic seat seed and returns a fresh `Agent`. The gym uses the environment's roles after reset, including Shared Dock's `dock`, `A`, and `B` and Guild Relay's rotated roles. A registered pool fills every partner seat from its eligible members. A pool constructed without members uses the self-play, historical, and scripted league above.

```python
from continuum_eval.agents import LLMAgentAdapter
from continuum_eval.envs.shared_dock import SharedDockPartner
from continuum_eval.gym import GRPOBatcher, GymConfig, MultiAgentTrainingGym, PartnerPool, PartnerSpec

pool = PartnerPool("shared_dock", seed=42, members=[
    PartnerSpec("dock-script-v1", lambda seed: SharedDockPartner("dock"), roles=frozenset({"dock"})),
    PartnerSpec("depot-model-v3", lambda seed: LLMAgentAdapter("depot", make_completion(seed)), roles=frozenset({"B"})),
])
gym = MultiAgentTrainingGym(GymConfig(env_name="shared_dock"), partner_pool=pool)
batcher = GRPOBatcher(gym)
group = batcher.collect_group(
    focal_dispatcher, focal_id="agent_1", group_size=4, seed=10_042,
    fixed_partners={"agent_0": "dock-script-v1"},
)
```

`make_completion(seed)` is your backend's seeded completion callback, and `focal_dispatcher` is the policy in dispatcher A's seat. Change the pool seed to vary roster draws independently of the world seed. The same pool seed, episode seed, seat, role, and policy catalog reproduce a draw without relying on previous episodes. Pin any subset of partner seats with `fixed_partners`. `gym.partner_assignments` and the GRPO export record the policy ID, role, and seed for each registered partner. Use an immutable checkpoint reference in the factory when the policy's weights need to be reproducible.

Each registered partner opens a fresh session and private store for each episode, including when it replaces another policy in the same seat. Shared-board persistence follows the gym's configured storage scope. With staged protocols such as Shared Dock handoff, `step_focal()` advances one round. Pass no turn while the focal seat has no available actions. Registered and legacy partners are called only on their active turns, and the GRPO collector handles inactive focal rounds and context resets automatically.
