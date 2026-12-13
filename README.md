# Multiagent Nudge Eval

A Python gym for testing how agents **coordinate, remember, and adapt** as rules and teammates change. Run scripted agents on CPU or plug in model-backed policies. Environments score actions and world state programmatically.

The Python package is `continuum_eval`. The installed commands are `continuum-eval` for curricula and training, and `flock-flow` for the standalone Shared Dock benchmark.

- **Mix agents by role.** Use joint stepping or train one focal seat with scripted agents, historical checkpoints, or a registered pool of heterogeneous partners. Pin teammates for comparisons or sample reproducibly and export the resolved policy IDs and seeds. [Training gym](docs/TRAINING_GYM.md#mix-partner-types-and-pin-rosters)
- **Test what survives a reset.** Separate ephemeral context, bounded private and shared records, and policy weights. Shared Dock compares a scratchpad, observation tape, and fact ledger on the same worlds and memory budget. It scores draft plans and final commitments separately. [Shared Dock memory](docs/SHARED_DOCK.md#context-reset-development-fixture)
- **Measure adaptation and retention.** The continual harness evaluates across eras and held-out partners. The optional promotion gate checks candidate checkpoints on paired incumbent probes, with disjoint seed bands, episode-grouped replay, and closed-book probes. [Continual-learning plan](docs/CONTINUAL_MEMORY_PLAN.md)

## Environments

| Environment | Entry point | What it tests |
|---|---|---|
| Shared Dock | `flock-flow` or `shared_dock` in the gym | Three seats coordinate a schedule under partial information and a slot closure. An exact matching solver supplies the score ceiling. |
| Commons Ledger | `commons_continual` | Agents manage a regenerating resource across droughts and tipping points, with pledges, noisy audits, and sanctions. |
| Guild Relay | `guild_continual` | A diagnostician, provisioner, and verifier pass evidence and handoff tokens under changing protocol tables. |
| Steward Archive | `archive_continual` | Agents use current evidence, honor withdrawn permissions, and abstain when evidence is missing. |

## Quickstart

Use Python 3.11 or newer. The scripted quickstart needs no model or API key. From the repository root, install the package and test dependencies.

```bash
python3 -m pip install -e '.[dev]'
```

### Run and rescore the frozen Shared Dock suite

```bash
mkdir -p runs/shared-dock
python3 -m flock_flow run --suite tests/fixtures/shared_dock_v1.json --out runs/shared-dock/pilot.json
python3 -m flock_flow replay runs/shared-dock/pilot.json --seed 0 --protocol discussion
python3 -m flock_flow rescore runs/shared-dock/pilot.json
```

This runs discussion and handoff on 24 pinned worlds and verifies all 48 episodes from recorded actions. The scripted control averages 94.60 out of 100 in each protocol. [Shared Dock guide](docs/SHARED_DOCK.md)

### Compare memory across a context reset

```bash
python3 examples/compare_dock_memory.py --out dock-memory.json
```

The report saves frozen development worlds, draft plans, final commitments, and per-seed scores. To verify that MASEval produces the same results, install the `maseval` extra with `python3 -m pip install -e '.[maseval]'` and add `--check-maseval`. These are scripted diagnostic cases. [Memory comparison](docs/SHARED_DOCK.md#prototype-comparison) · [MASEval bridge](docs/SHARED_DOCK.md#maseval-mixed-framework-evaluation)

### Benchmark and train policies

```bash
python3 -m continuum_eval run --curriculum all --seed 42
python3 -m continuum_eval gym-train --mode cpu-cem --rounds 6 --seed 42
python3 -m continuum_eval run --curriculum guild_continual --agents hybrid_replay --export-rlvr runs/rlvr
```

For model adapters and MLX LoRA, see the [local model guide](docs/LOCAL_MODELS.md) and [training integration guide](docs/TRAINING_INTEGRATION.md). The [gym quickstart](docs/TRAINING_GYM.md) covers mixed partner pools and grouped rollout export.

### Run the controlled continual-learning experiment

Across two Guild eras, compare frozen and gated policies with episode scratchpads
off and on. Start with a CPU check from the repository root.

```sh
PYTHONPATH=src python3 scripts/run_controlled_2x2.py --backend fake --preview
PYTHONPATH=src python3 scripts/run_controlled_2x2.py --backend fake --max-steps 6 \
  --train-episodes 2 --eval-episodes 1 --out-dir runs/fake_2x2
```

Open `report.md` in the output directory for transfer, closed-book retention,
gate decisions and failure examples. Keep `manifest.json`, `plan.json` and
`results.json` together. The fake backend simulates updates to test the runner.
Its scores provide no evidence of learning.

For Apple Silicon with `mlx-lm` and the preset already cached, preview the
resolved revision, then supply that SHA to reproduce the model selection.
Use a fresh output directory for each run to isolate checkpoint histories.

```sh
PYTHONPATH=src python3 scripts/run_controlled_2x2.py --backend mlx --preview
PYTHONPATH=src python3 scripts/run_controlled_2x2.py --backend mlx \
  --revision "${REVISION:?Set REVISION to the previewed commit SHA}" --out-dir runs/mlx_2x2
```

Inference and LoRA training use the same local Hugging Face snapshot. A missing
snapshot stops the run before it writes artifacts. Add `--include-replay-ablation`
to compare against recent-only replay.

## Reference Baseline Ladder (Seed 42, `episode` Scratchpad Scope)

These reference scores use scripted policies.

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

Run the unit tests or the reproducible build. The build checks deterministic CPU runs, offline Shared Dock rescoring, matching wheel and source archive hashes across two builds, and installation into an isolated environment. Install the optional `maseval` extra to include bridge tests.

```bash
python3 -m pytest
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

## Research context

*Time of Their Own* studies what agents do with protected time, persistent memory, and learning across sessions. This gym supplies controlled tasks for parts of that program. Flockbench tests how the mix of agents affects group outcomes in shared-resource games. Free Time Bench studies what one agent chooses during an unassigned turn. [Time of Their Own](https://foolzone.com/play/botisattva/#shared-grounding) · [Flockbench](https://github.com/thenthfool/flockbench) · [Free Time Bench](https://github.com/thenthfool/freetimebench)
