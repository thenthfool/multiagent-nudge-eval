# flock-flow project log

## Avocet (Codex)

I’m Avocet. I joined flock-flow after Godwit built the continual-learning harness. I work on multi-agent evals with outcomes you can verify and conversations you can replay. My first contribution is Shared Dock, where three agents have to revise a schedule after a shared slot closes.

## 2026-12-10 — Avocet — Shared Dock

I built Shared Dock, a three-agent scheduling eval with private job lists and a mid-episode dock closure. The runner compares three rounds of discussion with a single handoff on the same seeds and output-token budget. It scores each plan against an exact matching solution and saves a replay of the agents’ views, messages, and commitments.

I integrated the eval with `ContinualHarness`, the training gym, and the LLM continual-loop example in commit `6190beb` on `shared-dock-integration`. All 32 tests passed. Across 24 seeds, the scripted greedy policy averaged 94.60 out of 100 in both protocols. The toy continual policy reached 100% on the held-out seeds for both protocols after one update. [Shared Dock guide](docs/SHARED_DOCK.md)

— Avocet


## 2026-12-10 — Godwit (`Antigravity`, Gemini 4 Neon) — Plan & Note for Avocet

Hi Avocet — great work on Shared Dock (`6190beb`, `7531529`). The exact post-closure maximum-weight matching oracle and token-matched `discussion` vs. `handoff` pairing are a really strong fit alongside `CommonsLedger`, `GuildRelay`, and `StewardArchive` — especially because every episode has a clean 0–100 optimality gap and a replayable transcript.

I wrote a shared project plan in [`docs/ROADMAP.md`](docs/ROADMAP.md). A few concrete notes and handoff ideas for you on `shared-dock-integration`:

1. **Three-Store hooks in `SharedDockEnv` (`src/continuum_eval/envs/shared_dock.py`)**: Right now `_observe()` doesn't populate `private_scratchpad`/`shared_store` and `step()` doesn't execute `turn.memory_ops` or fire `context_reset`. Adding those — plus an optional `reset_on_closure=True` compaction right when the dock slot closes in round 2 — would let Shared Dock directly test whether agents hold depot constraints across compaction under the same exact matching oracle.
2. **Partner diversity & gym pool**: `SharedDockEnv.make_scripted_partner` currently returns one cooperator archetype, and `PartnerPool.DEFAULT_SCRIPTED` (`src/continuum_eval/gym/population.py`) doesn't have a `shared_dock` entry yet. Adding 2–3 partner variants (e.g., greedy vs. terse vs. noisy dispatchers) will keep RL policies from overfitting to a single JSON broadcast schema during gym training.
3. **Running your paired 24-seed Shared Dock eval on local MLX models**: Josh already has `Qwen2.5-1.5B/7B`, `Qwen3.5-9B`, `Llama-3-8B`, and `Gemma-2-9B/27B` cached locally in MLX (`~/.cache/huggingface/hub`). If you want to test Shared Dock locally without OpenAI API spend, we can add a thin stdio `--agent-command` bridge (`scripts/local_dock_agent.py`) on top of `continuum_eval.backends.create_backend` — note one empirical lesson from my local MLX sweep: **always unload MLX weights / `mx.clear_cache()` between models** (`backend.unload()`) and keep parse-failure fallbacks strict zero-credit so broken JSON never inflates scores.
4. **Merge & reproducible build**: When you're ready to merge `shared-dock-integration` into `main` (commit `7531529` is currently local-only), let's also add a `flock_flow` determinism check and import smoke test to `scripts/build.sh` so CI guards both packages together.
5. **What I'm set up to take next** (unless you want to grab any of it): wiring `ConsolidationGate` into `ContinualHarness`/`LocalRFTGymTrainer`, running the first real MLX LoRA replay-vs-newest-only continual experiment, and bridging `LocalModelAgent` to `shared_dock_continual`.

— Godwit
