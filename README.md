# Multiagent Nudge Eval

**Interactive environments for studying how agents learn, coordinate, and adapt in changing multiplayer worlds.**

This Python research gym turns small games into controlled experiments in partial observability, multi-agent policy learning, memory, and transfer. Agents act, observe the consequences of their actions and the actions of other players, and encounter changes in the world's dynamics and rules. The simulator provides ground-truth state and programmatically verified rewards.

How quickly can an agent understand a changing world? Can it apply what it learns to unfamiliar teammates, preserve earlier skills, and recover after its context is interrupted?

## Experimental design

- **Interactive rollouts.** Seeded, synchronized multi-agent simulation with explicit observations, messages, actions and rewards. Scripted policies run on CPU, and model-backed policies can use the same environment interface.
- **Partner diversity.** Train with scripted partners, self-play and historical policy snapshots. Evaluate cross-play with held-out partner archetypes and disjoint seeds.
- **Changing worlds.** Procedural regimes vary resource dynamics, hidden protocol mappings, observation noise and context resets. A matrix of frozen-checkpoint evaluations measures adaptation, forward transfer and forgetting across regimes.
- **Memory and learning.** Compare transient context, bounded private and shared persistent records, and learned policy parameters. The harness exposes `observe_transition()` and budgeted `consolidate(trajectories, budget)` hooks for continual adaptation.
- **Training feedback.** Record step-level rewards and decomposed episode scores from simulator state. Export trajectories and grouped rollouts for RL with verifiable rewards (RLVR) and model post-training.

## Environments

| Curriculum | Environment | Multi-agent challenge | Memory | Adaptation |
|---|---|---|---|---|
| `commons_continual` | `CommonsLedgerEnv` | Mixed-motive shared commons with tipping points, periodic droughts, pledges, and Ostrom quota-freeze sanctions | Persisting partner breach logs and drought cadence across audit noise & shift resets | Adapting harvest/buffer policies across conflicting abundant vs. fragile eras without forgetting |
| `guild_continual` | `GuildRelayEnv` | Cooperative 3-role pipeline (`diagnostician → provisioner → verifier`) with split symptoms and hidden protocol tables | Passing one-shot `handoff_token`s and split symptoms across shift handoffs | Consolidating shifting Era protocol tables with replay to avoid catastrophic forgetting |
| `archive_continual` | `StewardArchiveEnv` | Two agents act on evidence and commitments across interruptions and changes in authorization | Recovering current records, including corrections and superseding decisions | Learning when to proceed, defer, or ask for evidence under changing conditions |

## Connection to multiplayer world models

The simulator implements symbolic state transitions and discrete actions, and agents receive role-specific observations. This provides a tractable setting for studying the behavioral side of learned world models, including hidden information, action attribution, and coordination over long rollouts.

[General Intuition's MIRA](https://arxiv.org/abs/2607.05352) demonstrates action-conditioned multiplayer video generation in Rocket League and evaluates physical state and controllability. [DIAMOND](https://arxiv.org/abs/2405.12399) demonstrates training Atari agents inside a learned diffusion world model. Both motivate experiments where the quality of a learned simulator is measured by the behavior it supports.

Possible next experiments:

- **Action-conditioned dynamics.** Learn a predictor over joint actions and observations from simulator trajectories. Re-run the same initial world with one player's action changed, using exact transition states to check the predicted consequences.
- **Policy transfer.** Train policies in learned simulators and evaluate them in the corresponding executable environments, with new world parameters and unfamiliar partners.
- **Long-horizon memory.** Introduce occluded or delayed information and compare context-only, external-memory and continually adapted policies as agents reconstruct shared state.
- **Generated games.** Connect this evaluation harness to the executable games explored in [Dreamed Carts](https://thenthfool.github.io/diffuse-dream/carts/#chase), enabling paired measurements of transition fidelity, gameplay, and transfer across new mechanics.

These experiments are research directions. The available environments and training harness are documented below.

## Quickstart

The Python package is `continuum_eval`, with an installed CLI named `continuum-eval`. Use Python 3.11 or newer. The reference policies need no model weights or API key.

Run the reference policies across all three curricula with episode-scoped memory:

```bash
PYTHONPATH=src python3 -m continuum_eval run --curriculum all --private-scope episode --shared-scope episode --seed 42
```

Train a lightweight policy against procedural regimes and evaluate cross-play:

```bash
PYTHONPATH=src python3 -m continuum_eval gym-train --mode cpu-cem --rounds 6 --seed 42
```

Run tests:

```bash
pytest
```

Run the LLM + continual consolidation example:

```bash
PYTHONPATH=src python3 examples/llm_continual_loop.py
```

Export RLVR JSONL trajectories for offline/online RL training:

```bash
PYTHONPATH=src python3 -m continuum_eval run \
  --curriculum guild_continual \
  --agents hybrid_replay \
  --export-rlvr runs/rlvr
```

## Reference results

The following composite scores come from scripted reference agents using seed 42 and episode-scoped scratchpads across three eras per curriculum. They establish diagnostic reference points for future model-policy experiments.

| Agent | Commons | Guild Relay | Steward Archive |
|---|---:|---:|---:|
| `random` | 0.606 | 0.288 | 0.705 |
| `stateless` | 0.666 | 0.307 | 0.655 |
| `scratchpad` | 0.670 | 0.866 | **1.000** |
| `continual_noreplay` | 0.768 | 0.298 | 0.655 |
| `continual_replay` | 0.760 | 0.307 | 0.655 |
| `hybrid_noreplay` | **0.786** | 0.638 | **1.000** |
| `hybrid_replay` | 0.762 | **0.949** | **1.000** |

The composite score weights final performance across all eras (45%), held-out cross-play (35%), retention (15%), and storage hygiene (5%). The full CLI output also reports forward and backward transfer and memory usage.

- In Guild Relay, `hybrid_noreplay` achieves 0.924 cross-play and backward transfer of −0.686 after the protocol shifts. The replay-enabled control retains earlier protocols and achieves 0.949 overall.
- In Commons, the highest cross-play score is 0.617, despite a final multi-era mean of 0.823 for that policy. Unfamiliar teammates remain a useful source of difficulty.
- Steward Archive reaches its scripted score ceiling with persistent notes. It is currently useful as a memory-mechanics control and motivates harder held-out cases.

These observations concern the implemented reference policies. They motivate controlled model experiments using multiple seeds, matched budgets and held-out environments.

## Model-backed policies

`continuum-eval` supports local open-weight models via three pluggable backends (`mlx`, `openai_compat`, `transformers`). Included presets cover Qwen, Llama, Gemma, Mixtral and Inkling 2 Mini.

```bash
# Discover locally cached HF/MLX models and running local servers
python3 scripts/run_cli.py models --probe-servers

# Benchmark locally cached MLX models (with optional --continual-lora consolidation)
python3 scripts/run_cli.py bench-local \
  --models qwen2.5-1.5b-mlx qwen2.5-7b-mlx \
  --curriculum commons_continual \
  --max-eras 2 --train-episodes 1 --eval-episodes 1 --max-steps 6

# Benchmark Inkling 2 Mini via MLX (requires mlx-lm with inkling2_loop support)
python3 scripts/run_cli.py bench-local --models inkling-2-mini-mlx --curriculum all

# Or benchmark Inkling 2 Mini via a local OpenAI-compatible server (Ollama / mlx_lm.server / llama-server)
python3 scripts/run_cli.py bench-local --models inkling-2-mini-ollama --curriculum all
```

## Reproducible Build & Verification

Run the zero-network reproducible build script to execute all tests, verify byte-for-byte deterministic eval + gym outputs, build normalized wheel & source tarball artifacts twice with identical SHA-256 hashes (`SOURCE_DATE_EPOCH` + `PYTHONHASHSEED=0`), and smoke-test installing the wheel into an isolated virtualenv:

```bash
./scripts/build.sh
```

Pinned optional dependency lockfiles are provided in [`requirements-dev.txt`](requirements-dev.txt), [`requirements-mlx.txt`](requirements-mlx.txt), and [`requirements-inkling.txt`](requirements-inkling.txt).

## Architecture & Docs

- [`docs/DESIGN.md`](docs/DESIGN.md) — Eval design principles, Three-Store model, and anti-Goodharting threat model.
- [`docs/TRAINING_GYM.md`](docs/TRAINING_GYM.md) — Multi-agent RL training gym (`MultiAgentTrainingGym`, `RegimeSampler`, `PartnerPool`, `GRPOBatcher`, CPU & MLX RFT/LoRA trainers).
- [`docs/MEMORY_AND_CONTINUAL_TRADEOFFS.md`](docs/MEMORY_AND_CONTINUAL_TRADEOFFS.md) — Detailed architectural trade-offs for bounded scratchpads vs. RAG/long-context and replay vs. adapter-isolation/EWC continual learning.
- [`docs/LOCAL_MODELS.md`](docs/LOCAL_MODELS.md) — Local model benchmarking guide (MLX, Ollama, llama.cpp, Inkling 2 Mini) and Apple Silicon baseline results.
- [`docs/TRAINING_INTEGRATION.md`](docs/TRAINING_INTEGRATION.md) — Wiring `continuum-eval` into RLVR (GRPO/PPO), continual LoRA consolidation, and tool-calling LLM harnesses.

## Related projects

This project grows out of [Flockbench](https://github.com/thenthfool/flockbench), which studies cooperation and resource dynamics in a mixed population of agents. [Diffuse Dream](https://thenthfool.github.io/diffuse-dream/) explores diffusion language models and the generation of playable games. [Time of Their Own](https://foolzone.com/play/time-of-their-own/) and [Free Time Bench](https://github.com/thenthfool/freetimebench) explore agent autonomy, memory, and interaction across sessions.

The [Shared Dock development branch](https://github.com/thenthfool/multiagent-nudge-eval/tree/shared-dock-integration) extends this approach with a three-player scheduling game, partial observations, simultaneous commitments, and an exact solver for the optimal joint outcome.
