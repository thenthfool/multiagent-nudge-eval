# Multiagent Nudge Eval

**When one player gets better, does the group get better too?** This Python gym lets you change one policy, replay the same conditions, and measure what happens to everyone else. Test cooperation under scarcity, handoffs between specialists, and whether a learned strategy still works with unfamiliar partners.

**Run Commons Ledger or Guild Relay with 4, 6, 8, 12 or more players in one game.** Each seat gets its own observations, private memory and actions. Mix scripted agents, model-backed policies and frozen checkpoints in the [same roster](docs/TRAINING_GYM.md#mix-partner-types-and-pin-rosters). Game rules score actions and outcomes directly.

## Play a six-player game

Run from the repository root with Python 3.11 or newer. Both examples run on CPU without model weights or API keys.

```bash
python3 -m pip install -e '.[dev]'
python3 examples/commons_crossplay.py --players 6 --seed 42
```

Six players harvest a regenerating resource. Four cooperate and one sanctions players who break their pledges. The example plays the same world twice, changing only the strategy in `agent_0`.

| Policy in `agent_0` | Individual harvest | Group harvest | Rounds survived | Harvest equality |
|---|---:|---:|---:|---:|
| Cooperate | 28.00 | 168.00 | 20 / 20 | 1.000 |
| Greedy | 38.88 | 86.28 | 6 / 20 | 0.716 |

**The greedy player gained 10.88 units while the group lost 81.72.** It announced its high harvest honestly, so the player watching for broken promises never intervened. This is one scripted pair at seed 42. [Inspect the policies](src/continuum_eval/envs/commons_ledger.py) or [change the lineup](examples/commons_crossplay.py) to test a different enforcement rule.

## Games and player counts

| Game | Players per game | What players do | What to measure |
|---|---:|---|---|
| Commons Ledger | **2+** | Harvest, make pledges and sanction peers as droughts change the resource supply. | Individual and group yield, survival, equality, pledge keeping |
| Guild Relay | **3+** | Diagnose, patch and verify incidents using complementary private signals and a shared board. A six-player team has two specialists per role. | Completed tickets, unsafe patches, successful handoffs across resets |
| [Shared Dock](docs/SHARED_DOCK.md) | 3 fixed | A dock coordinator and two dispatchers reschedule jobs when a slot closes. | Shipped value against an exact optimum, invalid commitments |
| Steward Archive | 2 fixed | A researcher and steward decide which records to repair, release or leave alone. | Compliance, correct abstention, use of current evidence |

Commons and Guild default to three players. Set `--players` for a single curriculum or `GymConfig(num_agents=...)` for a [procedural game](docs/TRAINING_GYM.md#choose-the-player-count). The [multiplayer tests](tests/test_multiplayer.py) exercise both games with 4, 6, 8 and 12 simultaneous players.

## Test a policy with new teammates

Run a six-player Guild Relay team through three eras. Compare a scratchpad policy with one that also learns protocol mappings and replays earlier episodes.

```bash
python3 -m continuum_eval run --curriculum guild_continual --players 6 \
  --agents scratchpad hybrid_replay --seed 42 --json-out runs/guild-6.json
```

Read **Final Avg** for performance across all eras after training. **Cross-Play** keeps one player and replaces its five teammates with scripted partners on separate seeds after each era. For a comparison that holds the world fixed and changes just one player, use the Commons example above.

- **Change the population.** [Register a partner pool](docs/TRAINING_GYM.md#mix-partner-types-and-pin-rosters) and pin some seats while sampling the others. Rollouts record the selected policies, roles and seeds.
- **Change what players remember.** [Compare three memory designs](#compare-memory-across-a-context-reset) on identical worlds, or [separate scratchpad access from policy updates](#run-the-controlled-continual-learning-experiment).
- **Train and retest.** [Run a CPU policy search or export training trajectories](#benchmark-and-train-policies). Check earlier tasks and held-out partners before promoting a checkpoint.

## More experiments

The Python package is `continuum_eval`. The installed commands are `continuum-eval` for curricula and training, and `flock-flow` for the standalone Shared Dock benchmark.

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
python3 -m continuum_eval gym-train --mode cpu-cem --players 6 --rounds 6 --seed 42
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

## What changes when the team doubles?

These scripted runs keep the world settings and seed fixed. Adding players changes the resource pressure in Commons and the number of specialists available per ticket in Guild. The shared memory budget stays fixed. Compare policies **within a given game and team size** before drawing conclusions about scale.

| Game | Policy | Final Avg · 3 players | Final Avg · 6 players | Cross-Play · 3 players | Cross-Play · 6 players |
|---|---|---:|---:|---:|---:|
| Guild | `hybrid_replay` | 0.942 | 0.919 | 0.929 | 0.799 |
| Guild | `scratchpad` | 0.854 | 0.853 | 0.804 | 0.754 |
| Guild | `hybrid_noreplay` | 0.487 | 0.567 | 0.922 | 0.778 |
| Guild | `stateless` | 0.154 | 0.160 | 0.111 | 0.260 |
| Guild | `random` | 0.108 | 0.097 | 0.111 | 0.260 |
| Commons | `hybrid_replay` | 0.801 | 0.804 | 0.577 | 0.507 |
| Commons | `scratchpad` | 0.619 | 0.666 | 0.547 | 0.493 |
| Commons | `hybrid_noreplay` | 0.823 | 0.742 | 0.617 | 0.514 |
| Commons | `stateless` | 0.619 | 0.666 | 0.535 | 0.493 |
| Commons | `random` | 0.510 | 0.286 | 0.498 | 0.446 |

In Commons, the replay policy's final average barely changed while its cross-play score fell from 0.577 to 0.507. A useful follow-up is to replace one teammate at a time to identify which combinations strain cooperation. These single-seed measurements are reference checks. Repeat across seeds before ranking strategies.

<details>
<summary>Reproduce the table and inspect forgetting, transfer and memory use</summary>

```bash
for game in guild_continual commons_continual; do
  for n in 3 6; do
    python3 -m continuum_eval run --curriculum "$game" --players "$n" --seed 42 \
      --agents hybrid_replay scratchpad hybrid_noreplay stateless random \
      --json-out "runs/${game}-${n}.json"
  done
done
```

The default private and shared scratchpads reset each episode. The [score definitions](src/continuum_eval/metrics.py) include backward transfer, forward transfer, storage hygiene and the composite training objective.

</details>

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

- [`docs/DESIGN.md`](docs/DESIGN.md) — Evaluation design, memory architecture and safeguards against reward gaming.
- [`docs/TRAINING_GYM.md`](docs/TRAINING_GYM.md) — Multi-agent RL training gym (`MultiAgentTrainingGym`, `RegimeSampler`, `PartnerPool`, `GRPOBatcher`, CPU & MLX RFT/LoRA trainers).
- [Continual learning and memory plan](docs/CONTINUAL_MEMORY_PLAN.md)
- [`docs/MEMORY_AND_CONTINUAL_TRADEOFFS.md`](docs/MEMORY_AND_CONTINUAL_TRADEOFFS.md) — Detailed architectural trade-offs for bounded scratchpads vs. RAG/long-context and replay vs. adapter-isolation/EWC continual learning.
- [`docs/LOCAL_MODELS.md`](docs/LOCAL_MODELS.md) — Local model benchmarking guide (MLX, Ollama, llama.cpp, Inkling 2 Mini) and Apple Silicon baseline results.
- [`docs/TRAINING_INTEGRATION.md`](docs/TRAINING_INTEGRATION.md) — Wiring `continuum-eval` into RLVR (GRPO/PPO), continual LoRA consolidation, and tool-calling LLM harnesses.

## Research context

[Softmax’s research on organic alignment](https://softmax.com/mission) asks how individuals with different roles come to pursue shared goals. Two experiments here address observable parts of that question. Commons measures when individual gains undermine the group. Guild tests whether specialists can sustain cooperation as the rules and roster change. Roles in Guild are assigned, so success alone cannot demonstrate that specialization emerged spontaneously.

*Time of Their Own* studies what agents do with protected time, persistent memory, and learning across sessions. This gym supplies controlled tasks for parts of that program. Flockbench tests how the mix of agents affects group outcomes in shared-resource games. Free Time Bench studies what one agent chooses during an unassigned turn. [Time of Their Own](https://foolzone.com/play/botisattva/#shared-grounding) · [Flockbench](https://github.com/thenthfool/flockbench) · [Free Time Bench](https://github.com/thenthfool/freetimebench)
