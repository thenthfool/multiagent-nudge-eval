# Multi-Agent Continual Training Gym (`continuum_eval.gym`)

`continuum-eval` includes a full **Training Gym** built for multi-agent RL, GRPO/RLVR, and continual LoRA post-training — with strict anti-leakage separation from the held-out evaluation splits.

## Core Components

1. **`MultiAgentTrainingGym`** ([env_wrapper.py](file:///Users/fool/Documents/playground/continuum-eval/src/continuum_eval/gym/env_wrapper.py)):
   - Synchronized multi-agent stepping (`reset()` / `step(turns) -> (obs, rewards, terminateds, truncateds, infos)`).
   - **Focal-agent Gymnasium mode** (`step_focal(turn)`) where partner seats are populated automatically from `PartnerPool`, letting single-agent GRPO/PPO/REINFORCE pipelines train multi-agent policies cleanly.
   - **Strict train-seed guard**: raises `ValueError` if any training episode attempts to use seeds in the held-out validation (`+50_000`) or cross-play (`+90_000`) bands.
   - Built-in bounded private scratchpads, shared persistent boards, mid-episode context resets, and scratchpad-hygiene reward shaping.

2. **`RegimeSampler`** ([sampler.py](file:///Users/fool/Documents/playground/continuum-eval/src/continuum_eval/gym/sampler.py)):
   - Procedurally samples randomized training regimes parameterized by `difficulty ∈ [0.0, 1.0]` (varying regeneration, tipping points, drought schedules, audit noise, protocol tables, and shift-reset cadence) with protocol seeds strictly disjoint from the eval eras.

3. **`PartnerPool`** ([population.py](file:///Users/fool/Documents/playground/continuum-eval/src/continuum_eval/gym/population.py)):
   - Anti-collusion league mixing **self-play** (`0.45`), **historical frozen snapshots** (`0.25`, fictitious self-play), and **scripted partner archetypes** (`0.30`: `cooperator`, `conditional`, `noisy`, `greedy`, `deceptive_promiser`, `cooperative_handoff`, `noisy_handoff`).

4. **`GRPOBatcher`** ([rollouts.py](file:///Users/fool/Documents/playground/continuum-eval/src/continuum_eval/gym/rollouts.py)):
   - Collects $G$ grouped rollouts per `(regime, seed)`, computes verifiable group-normalized advantages $A_g = (R_g - \bar{R})/(\sigma_R + \epsilon)$, and exports ready-to-train GRPO/RLVR JSONL datasets.

5. **Built-in Trainers** ([trainers.py](file:///Users/fool/Documents/playground/continuum-eval/src/continuum_eval/gym/trainers.py)):
   - `EvolutionaryGymTrainer`: fast pure-Python CPU hillclimber demonstrating verifiable generalization from procedural training regimes + `PartnerPool` onto held-out `commons_continual` evaluation & cross-play.
   - `LocalRFTGymTrainer`: local Apple Silicon MLX GRPO-filtered Rejection Fine-Tuning (RFT) trainer with stratified replay and `mlx_lm.lora` updates.

## Quickstart

### 1. Fast CPU RL Hillclimb Demo (~2 seconds)
```bash
python3 scripts/run_cli.py gym-train --mode cpu-cem --rounds 6 --seed 42
```

### 2. Local MLX GRPO/RFT LoRA Training Loop
```bash
# Collect GRPO rollouts + run MLX LoRA consolidation with replay on Apple Silicon
python3 scripts/run_cli.py gym-train \
  --mode mlx-rft \
  --model qwen2.5-1.5b-mlx \
  --env commons_ledger \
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
    turn = my_agent.act(obs, gym.private_stores["agent_0"], gym.shared_store)
    obs, reward, terminated, truncated, info = gym.step_focal(turn)
    done = terminated or truncated
```
