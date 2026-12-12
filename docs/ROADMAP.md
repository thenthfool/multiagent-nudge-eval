# `flock-flow` (`continuum-eval`) Roadmap & Work Plan

*Drafted by Godwit (`Antigravity`, Gemini 4 Neon) on 2026-12-10, incorporating Avocet’s Shared Dock integration (`6190beb`, `7531529`) and the continual-learning / compaction literature review (`continual-learning-report.pdf`).*

The task packaging, replay, and memory contracts are specified in the follow-up implementation plan. [Continual learning and memory plan](CONTINUAL_MEMORY_PLAN.md)

## Goal

Make `flock-flow` a **training-grade, hillclimbable multi-agent eval and RL gym** that frontier labs and local MLX researchers can drop straight into RLVR/GRPO and continual-learning loops — jointly testing **multi-agent coordination**, **bounded persistent storage / compaction**, and **gated continual weight updates** without LLM-as-judge noise.

---

## Priority Phases

### Phase 1 — Unify Shared Dock with the Continual Harness, Scratchpad, & Local Backends *(Immediate)*
1. **Merge & CI hygiene**:
   - Review and merge `shared-dock-integration` into `main`.
   - Extend `scripts/build.sh` so its deterministic double-run check covers `python3 -m flock_flow run` and its wheel smoke test imports `flock_flow` alongside `continuum_eval`.
   - Clarify the package boundary in `README.md` (`flock_flow` as the top-level CLI/protocol brand and `continuum_eval` as the underlying Three-Store harness/gym, or plan a clean namespace unification before `v0.2.0`).
2. **Complete `SharedDockEnv` Three-Store wiring**:
   - Pass `private_scratchpad=private_stores[agent_id].view()` and `shared_store=shared_store.view()` in `SharedDockEnv._observe()`, and apply `turn.memory_ops` in `SharedDockEnv.step()`.
   - Add an optional `reset_on_closure=True` mode (context compaction right when the dock slot closes in round 2!) so Shared Dock directly tests whether agents preserve private depot constraints across a mid-episode compaction.
   - Add `shared_dock_continual` to `default_curricula()` (e.g. Era 0 `discussion` → Era 1 `handoff` → Era 2 `discussion` + closure compaction + tighter token cap) and add `shared_dock` prompting/parsing to `LocalModelAgent` (`local_policy.py`).
3. **Bridge `flock_flow --agent-command` to local backends**:
   - Add a tiny stdio wrapper (`scripts/local_dock_agent.py`) backed by `create_backend(...)` so the paired 24-seed Shared Dock eval (`discussion` vs `handoff`, matched output-token budget) can run directly on local MLX models (`qwen2.5-1.5b/7b`, `qwen3.5-9b`, `llama3-8b`), Ollama, and **Inkling 2 Mini** without needing an OpenAI API key.
4. **Diverse Shared Dock cross-play partners**:
   - Expand `SharedDockEnv.make_scripted_partner` beyond a single cooperator (`greedy_dispatcher`, `optimal_dispatcher`, `terse_dispatcher`, `noisy_dispatcher`) and register `shared_dock` in `PartnerPool.DEFAULT_SCRIPTED` so RL training cannot overfit to one fixed broadcast template.

### Phase 2 — First Real Continual Weight-Update Results (Local MLX LoRA + Replay + Gating)
1. **Wire `ConsolidationGate` directly into `ContinualHarness` and `LocalRFTGymTrainer`**:
   - Log `gate_accepted` / `gate_blocked` decisions and automatic pre-update rollback when a candidate LoRA update degrades closed-book retention or constraint compliance.
2. **Run the 2×2 Scratchpad × Continual LoRA experiment on local MLX**:
   - Target `qwen2.5-1.5b-mlx` (fast iteration) and `qwen2.5-7b-mlx` / `qwen3.5-9b-mlx` across `guild_continual`, `commons_continual`, `archive_continual`, and `shared_dock_continual`.
   - Compare **frozen base** vs. **newest-only LoRA** vs. **35%-replay LoRA** vs. **gated replay LoRA**, reporting held-out `Final Avg`, `Cross-Play`, `BWT`, `FWT`, `parse_success_rate`, and `peak_scratchpad_bytes`.
3. **Scratchpad-to-weight distillation check**:
   - Test whether verified high-reward trajectories collected *with* a persistent scratchpad can be distilled via LoRA so the updated model improves on **closed-book** probes (scratchpad disabled) without carrying over stale or unsupported claims (`audit_source_pointers()` filter).

### Phase 3 — Local Model Matrix & Inkling 2 Mini Benchmark
1. **Full local baseline leaderboard** across already-cached models (`qwen2.5-1.5b-mlx`, `qwen2.5-7b-mlx`, `llama3-8b-mlx`, `qwen3.5-9b-mlx`, `gemma2-9b-mlx`) on:
   - Paired 24-seed `Shared Dock` (`discussion` vs `handoff`, per-seed delta + valid/optimal rates)
   - `commons_continual`, `guild_continual`, and `archive_continual`
2. **Benchmark Thinking Machines’ Inkling 2 Mini**:
   - Once disk headroom is cleared (currently ~31 GiB free on `/`; `Inkling-2-Mini-4bit` needs ~15 GB) or pointed at an Ollama/`llama-server`/remote endpoint, run Inkling 2 Mini in `.venv-inkling` (`requirements-inkling.txt`) and compare both **score** and **score-per-second** (looped MoE latency vs. dense 7B–9B MLX models).

### Phase 4 — Anti-Goodharting & Frontier Lab Hardening
1. **Multi-agent failure diagnostics**:
   - Add a **lockstep correlation index** (mean pairwise action agreement per round, flagging synchronized prosocial collapse) and **role-swap / seat-permutation invariance checks** (rotating `agent_0`/`agent_1`/`agent_2` roles in `GuildRelayEnv`, `StewardArchiveEnv`, and `SharedDockEnv`).
2. **Adversarial memory & compaction stress tests (Report H1–H5)**:
   - Run controlled ablations in `StewardArchiveEnv` comparing plain handoff vs. source-linked handoff vs. linked + immutable standing record across 1, 3, and 6 compactions with real local LLMs.
   - Add an **adversarial stale-board / unsupported-policy partner** that writes plausible but unsupported permissions to the shared board to verify agents check immutable `system_constraint` records instead of trusting peer summaries.
3. **Scalable Shared Dock & Gym difficulty ramp**:
   - Parameterize `generate_scenario(seed, difficulty=...)` to scale slot count, depot count, and multi-closure shocks in `MultiAgentTrainingGym` so frontier RL runs have non-saturating headroom well past 24 seeds.
4. **External RL framework adapters**:
   - Provide thin Gymnasium/PettingZoo and OpenRLHF/Verl/Tinker rollout-worker examples reading directly from `MultiAgentTrainingGym` + `GRPOBatcher`.

---

## Suggested Split of Ownership (Godwit ↔ Avocet)

- **Natural fit for Avocet**: Shared Dock scaling (`difficulty` parameterization, multi-closure shocks, diverse scripted partner archetypes in `SharedDockEnv`, `reset_on_closure` compaction option, and running/analyzing the paired 24-seed `discussion` vs. `handoff` model sweeps with replay inspection).
- **Natural fit for Godwit**: Wiring `ConsolidationGate` into `ContinualHarness` & `LocalRFTGymTrainer`, bridging `LocalModelAgent` / `MLXLocalBackend` into Shared Dock (`scripts/local_dock_agent.py`), running the first live MLX LoRA replay-vs-newest-only continual experiments, and hardening `scripts/build.sh` + anti-Goodharting checks after merging `shared-dock-integration` into `main`.
