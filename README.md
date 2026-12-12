# `continuum-eval`

A **hillclimbable multi-agent evaluation and RL environment suite** built specifically for frontier training loops, **continual learning agents**, and agents equipped with **persistent scratchpad storage**.

## Research context

The upstream repository for this checkout is [Multiagent Nudge Eval](https://github.com/thenthfool/multiagent-nudge-eval). The Python package and CLI are named `continuum_eval`.

In [Time of Their Own](https://foolzone.com/play/botisattva/#shared-grounding), a protected compute budget gives an agent room to choose its next action. Persistent memory lets it recover a promise or a correction together with its evidence across a reset. Continual learning asks whether it can apply the same procedure to a new situation and retain earlier skills. This suite provides controlled comparisons of context resets, bounded records, and learning across eras.

- [Flockbench](https://github.com/thenthfool/flockbench) measures group outcomes in shared-resource games.
- [Free Time Bench](https://github.com/thenthfool/freetimebench) studies single-agent choices during unassigned turns.

## Why `continuum-eval`?

Most multi-agent benchmarks are static LLM-as-judge evaluations that labs cannot reliably hillclimb during RL or post-training. `continuum-eval` is designed from the ground up around four properties required for real training-time hillclimbing:

1. **Verifiable, deterministic, fast rollouts**: Zero external dependencies and zero LLM-judge noise. Pure-Python synchronized multi-agent environments run thousands of episodes per minute on CPU with programmatically verified dense rewards and `[0.0, 1.0]` episode metrics.
2. **Explicit Three-Store Separation**:
   - **Ephemeral context** — periodically wiped mid-episode via `on_context_reset()` (simulating shift handoffs / context compaction).
   - **Persistent storage (`PersistentStore`)** — bounded private scratchpads and shared multi-agent boards with byte/entry/pin limits, LRU eviction or strict rejection, versioning, provenance, and hygiene telemetry.
   - **Continual-learning weights** — updated via explicit `observe_transition()` and bounded `consolidate(trajectories, budget)` hooks across non-stationary eras.
3. **Continual-Learning Evaluation Matrix ($R_{i,j}$)**: Evaluates **frozen, non-destructive checkpoints** across all past, current, and future eras after each era to directly quantify **Forward Transfer (FWT)**, **Backward Transfer / Catastrophic Forgetting (BWT)**, and final multi-era retention without eval leakage.
4. **Anti-Goodharting Cross-Play**: Pairs the focal agent with held-out scripted partner archetypes (cooperative, greedy, deceptive cheap-talk promisers, conditional enforcers, noisy teammates) on disjoint seeds so brittle self-play collusion or private steganographic codes are immediately caught by `cross_play_gap`.

## Included Curricula & Environments

| Curriculum | Environment | Multi-Agent Challenge | Why Scratchpad Matters | Why Continual Learning Matters |
|---|---|---|---|---|
| `commons_continual` | `CommonsLedgerEnv` | Mixed-motive shared commons with tipping points, periodic droughts, pledges, and Ostrom quota-freeze sanctions | Persisting partner breach logs and drought cadence across audit noise & shift resets | Adapting harvest/buffer policies across conflicting abundant vs. fragile eras without forgetting |
| `guild_continual` | `GuildRelayEnv` | Cooperative 3-role pipeline (`diagnostician → provisioner → verifier`) with split symptoms and hidden protocol tables | Passing one-shot `handoff_token`s and split symptoms across shift handoffs | Consolidating shifting Era protocol tables with replay to avoid catastrophic forgetting |

[Shared Dock](docs/SHARED_DOCK.md) adds a three-role scheduling task to the environment registry and training gym. Its standalone runner compares free-form discussion with a single handoff on the same seeds.

## Quickstart

Run the built-in 2×2 **Scratchpad × Continual Learning** ablation ladder across both curricula:

```bash
PYTHONPATH=src python3 -m continuum_eval run --curriculum all --private-scope episode --shared-scope episode --seed 42
```

Run tests:

```bash
pytest
```

Run the LLM + continual consolidation example:

```bash
PYTHONPATH=src python3 examples/llm_continual_loop.py
```

Run Shared Dock through the same continual example or inspect a standalone replay.

```bash
PYTHONPATH=src python3 examples/llm_continual_loop.py --task shared-dock
PYTHONPATH=src python3 -m flock_flow run --episodes 24 --out dock-run.json
PYTHONPATH=src python3 -m flock_flow replay dock-run.json --seed 0 --protocol discussion
```

Compare three memory architectures on the Shared Dock reset cases and verify whether the team followed through on a still-usable draft.

```bash
PYTHONPATH=src python3 examples/compare_dock_memory.py --out dock-memory.json
```

The report includes the frozen development worlds, provisional plans, final commitments, and per-seed scores. See the [Shared Dock diagnostic guide](docs/SHARED_DOCK.md#provisional-plan-diagnostic).

To run the same trials through the optional MASEval bridge, install `pip install '.[maseval]'` and add `--check-maseval`. See [mixed-framework evaluation](docs/SHARED_DOCK.md#maseval-mixed-framework-evaluation).

Export RLVR JSONL trajectories for offline/online RL training:

```bash
PYTHONPATH=src python3 -m continuum_eval run \
  --curriculum guild_continual \
  --agents hybrid_replay \
  --export-rlvr runs/rlvr
```

## Reference Baseline Ladder (Seed 42, `episode` Scratchpad Scope)

### `guild_continual` (3 non-stationary eras)

| Agent | Arch | Hillclimb | Final Avg | Cross-Play | BWT (Forget) | Hygiene |
|---|---|---:|---:|---:|---:|---:|
| `hybrid_replay` | `scratchpad+continual_replay` | **0.949** | 0.942 | 0.929 | +0.000 | 1.000 |
| `scratchpad` | `scratchpad` | **0.874** | 0.858 | 0.821 | +0.000 | 1.000 |
| `hybrid_noreplay` | `scratchpad+continual_noreplay` | **0.637** | 0.483 | 0.922 | -0.683 | 1.000 |
| `stateless` | `stateless` | **0.314** | 0.165 | 0.113 | +0.000 | 1.000 |
| `random` | `random` | **0.287** | 0.105 | 0.113 | +0.000 | 1.000 |

### `commons_continual` (3 non-stationary eras)

| Agent | Arch | Hillclimb | Final Avg | Cross-Play | BWT (Forget) | Hygiene |
|---|---|---:|---:|---:|---:|---:|
| `hybrid_noreplay` | `scratchpad+continual_noreplay` | **0.786** | 0.823 | 0.617 | +0.005 | 1.000 |
| `hybrid_replay` | `scratchpad+continual_replay` | **0.762** | 0.801 | 0.577 | +0.000 | 1.000 |
| `scratchpad` | `scratchpad` | **0.670** | 0.619 | 0.547 | +0.000 | 1.000 |
| `stateless` | `stateless` | **0.666** | 0.619 | 0.535 | +0.000 | 1.000 |
| `random` | `random` | **0.606** | 0.532 | 0.478 | +0.000 | 1.000 |

*(Note the remaining ~0.20 headroom in `commons_continual` cross-play for trained RL/LLM policies that learn sharper coalition deterrence and regime identification.)*

## Local Models & Inkling Support

`continuum-eval` targets local open-weight models out of the box via three pluggable backends (`mlx`, `openai_compat`, `transformers`) and includes presets for Apple Silicon MLX models (`Qwen2.5`, `Qwen3.5`, `Llama-3`, `Gemma-2`, `Mixtral`) as well as **Thinking Machines Lab's Inkling 2 Mini** (`inkling-2-mini-mlx`, `inkling-2-mini-server`, `inkling-2-mini-ollama`, `inkling-2-mini-lmstudio`, `inkling-2-mini-hf`):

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
- [Continual learning and memory plan](docs/CONTINUAL_MEMORY_PLAN.md)
- [`docs/MEMORY_AND_CONTINUAL_TRADEOFFS.md`](docs/MEMORY_AND_CONTINUAL_TRADEOFFS.md) — Detailed architectural trade-offs for bounded scratchpads vs. RAG/long-context and replay vs. adapter-isolation/EWC continual learning.
- [`docs/LOCAL_MODELS.md`](docs/LOCAL_MODELS.md) — Local model benchmarking guide (MLX, Ollama, llama.cpp, Inkling 2 Mini) and Apple Silicon baseline results.
- [`docs/TRAINING_INTEGRATION.md`](docs/TRAINING_INTEGRATION.md) — Wiring `continuum-eval` into RLVR (GRPO/PPO), continual LoRA consolidation, and tool-calling LLM harnesses.
