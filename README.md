# Multiagent Nudge Eval

**How can a flock of different agents learn to build things together?**

![Pixel-art orchard in which a fox, beaver, emu, owl, tortoise, octopus, bee and wheeled robot collaboratively weave a basket while exchanging suggestions.](docs/images/playground-of-nudges.png)

*A playground of nudges. Agents with different bodies and abilities offer suggestions, test ideas, and contribute to a shared construction.*

This is a research gym for multi-agent learning in interactive environments. Players see different parts of a changing world, influence each other's outcomes, and learn from the consequences of their actions. We can vary their capabilities, partners, memory, and opportunities to communicate, then measure whether their individual and collective skills transfer.

The current environments provide executable symbolic simulations, procedural variation, policy training, and programmatic scoring. They run on a CPU and accept language-model policies through the same interface. I want to extend this work toward flocks of embodied agents capable of collaborative physical construction.

[Run the experiments](#quickstart) · [Reference results](#reference-results) · [Research direction](#from-executable-games-to-learned-world-models) · [Collective construction](#collective-construction)

## Example — learning to manage a shared resource

In Commons Ledger, three players decide how much to harvest from a shared stock. Harvesting earns an immediate reward. The group's future opportunities depend on how much stock survives, the regeneration rate, the tipping point, and periodic droughts.

Players receive noisy reports of their peers' behavior. They can communicate pledges and sanction breaches. The environment scores individual welfare, group survival, and resource health. Success therefore requires adapting both to the resource dynamics and to the behavior of the other players.

## Environments

| Environment | Interaction | What changes |
|---|---|---|
| [Commons Ledger](src/continuum_eval/envs/commons_ledger.py) | Three players harvest and coordinate around a shared resource | Regeneration, droughts, tipping points and partner strategies |
| [Guild Relay](src/continuum_eval/envs/guild_relay.py) | Three players exchange private evidence to diagnose and verify a ticket | Hidden protocol mappings, problem complexity and handoff timing |
| [Steward Archive](src/continuum_eval/envs/steward_archive.py) | Two players recover evidence and act on commitments | Context resets, time gaps and superseding decisions |
| [Shared Dock](https://github.com/thenthfool/multiagent-nudge-eval/blob/shared-dock-integration/docs/SHARED_DOCK.md) (development branch) | Three players negotiate a schedule from private information, then commit independently | Job eligibility, slot closures and communication protocols |

### Shared Dock — a small multiplayer coordination benchmark

Shared Dock couples three independently controlled roles with an exact matching solver. In the seed-zero example, the greedy policy coordinates a feasible schedule worth 10 points, while the globally optimal schedule is worth 19. The recorded observations and commitments make the missed opportunity directly inspectable.

The development branch includes a frozen 24-world suite, paired discussion and handoff protocols with equal output-token caps, and offline verification from the recorded actions. The scripted greedy control averages 94.60/100 under both protocols across the suite. [Walkthrough and replay instructions](https://github.com/thenthfool/multiagent-nudge-eval/blob/shared-dock-integration/docs/SHARED_DOCK.md).

## Quickstart

The Python package is `continuum_eval`, with an installed CLI named `continuum-eval`. Use Python 3.11 or newer. The reference policies need no model weights or API key.

Run the reference policies across all three available main-branch curricula with episode-scoped memory.

```bash
PYTHONPATH=src python3 -m continuum_eval run --curriculum all --private-scope episode --shared-scope episode --seed 42
```

Train a lightweight policy on procedurally sampled worlds and evaluate cross-play.

```bash
PYTHONPATH=src python3 -m continuum_eval gym-train --mode cpu-cem --rounds 6 --seed 42
```

Export scored trajectories for reinforcement learning with verifiable rewards (RLVR).

```bash
PYTHONPATH=src python3 -m continuum_eval run \
  --curriculum guild_continual \
  --agents hybrid_replay \
  --export-rlvr runs/rlvr
```

## Reference results

In the six-round CPU cross-entropy policy-search example, the held-out composite score rises from **0.510 to 0.649**, reaching 0.674 in round five (seed 42). This is a lightweight policy optimization experiment within the Commons simulator.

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

## Experimental controls

- **Partner populations.** Train against self-play, historical policy snapshots and scripted partners. Test compatibility with unfamiliar partner archetypes on disjoint seeds.
- **World dynamics.** Procedurally sample resource parameters, protocol mappings and observation noise. Evaluate frozen policy checkpoints before and after regime changes.
- **Persistent learning.** Independently vary ephemeral context, bounded private or shared memory, and model or policy parameters. Use `observe_transition()` and budgeted `consolidate()` hooks for adaptation.
- **Ground truth.** Synchronized simulator transitions give programmatic reward and task metrics independent of model judgments. Export trajectories and grouped rollouts for training and evaluation.

## From executable games to learned world models

[General Intuition's MIRA](https://arxiv.org/abs/2607.05352) studies learning a common multiplayer world from individual players' observations and actions. Its physical-state and action-following evaluations point to a broader question about what an agent learns through interaction. [DIAMOND](https://arxiv.org/abs/2405.12399) demonstrates training policies in a diffusion world model of Atari.

The environments here implement symbolic transitions, discrete actions and player-specific observations. A possible next experiment is to pair one of these executable games with a learned, joint-action-conditioned world model.

1. **Collect play trajectories.** Sample teammates, world parameters and initial states. Save each player's observations and actions alongside privileged simulator state.
2. **Learn world dynamics.** Compare autoregressive, state-space and diffusion predictors on the same data. Train with partial observations, withholding privileged state for evaluation.
3. **Intervene.** Start from the same world and change one player's action. Measure whether the learned model predicts the resulting state and reward changes, and whether these effects remain coherent over longer rollouts.
4. **Train and transfer.** Train a policy inside the learned model and evaluate it in the original simulator, with new teammates and world parameters. Report real-environment performance, transfer, forgetting and recovery after an observation reset.

The [Dreamed Carts](https://thenthfool.github.io/diffuse-dream/carts/#chase) experiments provide a possible extension to visual environments. Generated executable games could supply ground-truth transition functions and renderings, while the policies observe only game frames and actions. These are proposed research experiments alongside the existing gym.

## Collective construction

Imagine a flock weaving a large basket. A flying agent scouts difficult-to-reach parts, a dexterous agent weaves flexible strips, and a strong ground-based agent holds the structure in tension. Each agent has a partial view of the emerging object and a different set of possible actions. The flock learns both the physics of the material and how to coordinate its complementary capabilities.

The construction could begin as a discrete assembly game with local connections, then extend to flexible strips with bending, contact, and friction. The finished basket provides measurable outcomes including enclosed volume, load capacity, material efficiency, and completion time.

### Learning through suggestions

Agents can teach and learn from one another while they play. A helpful nudge might be a new weaving pattern, a warning that a joint is unstable, or an offer to hold a strip in tension. An agent receiving the suggestion can try it, adapt it, or carry on with its own approach. The consequences are visible in the shared world, and useful discoveries can be recorded or consolidated into future policies.

The current gym has explicit messages, actions, and rewards. A proposed experiment would use those channels to compare independent play, peer-to-peer suggestions, and centralized guidance under matched communication and compute budgets. The same starting conditions would let us measure whether suggestions improve collective construction, help agents discover reusable skills, and continue to help when teammates or task geometry change.

This direction connects my physics simulation and geometry processing background with multi-agent learning, interactive world models, and continual learning.

## Model-backed policies

`continuum-eval` supports local open-weight models via three pluggable backends (`mlx`, `openai_compat`, `transformers`). Included presets cover Qwen, Llama, Gemma, Mixtral and Inkling 2 Mini.

The [continual consolidation example](examples/llm_continual_loop.py) illustrates the connection between policy inference, experience collection and updates.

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

For the unit tests alone, run `python3 -m pytest`.

Pinned optional dependency lockfiles are provided in [`requirements-dev.txt`](requirements-dev.txt), [`requirements-mlx.txt`](requirements-mlx.txt), and [`requirements-inkling.txt`](requirements-inkling.txt).

## Architecture & Docs

- [`docs/DESIGN.md`](docs/DESIGN.md) — Eval design principles, Three-Store model, and anti-Goodharting threat model.
- [`docs/TRAINING_GYM.md`](docs/TRAINING_GYM.md) — Multi-agent RL training gym (`MultiAgentTrainingGym`, `RegimeSampler`, `PartnerPool`, `GRPOBatcher`, CPU & MLX RFT/LoRA trainers).
- [`docs/MEMORY_AND_CONTINUAL_TRADEOFFS.md`](docs/MEMORY_AND_CONTINUAL_TRADEOFFS.md) — Detailed architectural trade-offs for bounded scratchpads vs. RAG/long-context and replay vs. adapter-isolation/EWC continual learning.
- [`docs/LOCAL_MODELS.md`](docs/LOCAL_MODELS.md) — Local model benchmarking guide (MLX, Ollama, llama.cpp, Inkling 2 Mini) and Apple Silicon baseline results.
- [`docs/TRAINING_INTEGRATION.md`](docs/TRAINING_INTEGRATION.md) — Wiring `continuum-eval` into RLVR (GRPO/PPO), continual LoRA consolidation, and tool-calling LLM harnesses.

## Related projects

This project grows out of [Flockbench](https://github.com/thenthfool/flockbench), which studies cooperation and resource dynamics in a mixed population of agents. [Diffuse Dream](https://thenthfool.github.io/diffuse-dream/) explores diffusion language models and the generation of playable games. [Time of Their Own](https://foolzone.com/play/time-of-their-own/) and [Free Time Bench](https://github.com/thenthfool/freetimebench) explore agent autonomy, memory, and interaction across sessions.
