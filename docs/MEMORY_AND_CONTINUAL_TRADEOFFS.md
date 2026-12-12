# Design Trade-Offs: Memory System & Continual Learning

This note documents the deliberate architectural trade-offs behind `continuum-eval`'s persistent scratchpad system (`PersistentStore`) and continual-learning lifecycle (`observe_transition` / `consolidate`), alongside the alternatives labs may choose to implement and benchmark inside the harness.

---

## 1. Persistent Memory / Scratchpad Trade-Offs

`continuum-eval` uses a **bounded, versioned, key-value persistent store** with optional **pinning**, configurable **eviction policies** (`reject` vs. `lru_unpinned`), explicit **persistence scopes** (`none`, `episode`, `era`, `lifetime`), and a separation between **private scratchpad** and **shared workspace board**.

### Key-Value + Pinned Records vs. Alternatives

| Memory Design | Strengths | Weaknesses / Failure Modes | When It Wins |
|---|---|---|---|
| **Bounded KV + Pins** *(current default)* | Deterministic byte/entry accounting; explicit overwrite (`write`) vs. log (`append`) vs. prune (`delete`); easy for small local models (1.5B–9B) to emit as compact JSON `memory_ops`; clean hygiene metric. | No built-in semantic similarity retrieval; requires the agent to choose sensible key naming conventions (`rule:<era>:<sig>`, `token:<tid>`). | Structured working state, shift handoffs, exact tokens/IDs, partner ledgers, tight memory budgets. |
| **Append-Only Event Log / Transcript** | Zero key-design burden; preserves chronological ordering naturally. | Rapidly blows byte/token budgets; stale facts accumulate alongside corrections; hard for smaller local models to reconcile contradictory entries after compaction. | Short-horizon debugging or auditing trails where full history fits inside budget. |
| **Vector / Semantic RAG Store** | Scales to thousands of unstructured notes; forgiving of inconsistent naming. | Non-deterministic retrieval drift across embedding models; poor at exact key updates/deletes (retrieves stale pre-shift rules alongside new ones!); hides whether the agent actually curated state. | Large open-ended knowledge bases (e.g., long multi-repo coding or literature curation). |
| **Hierarchical Filesystem / Markdown Notes** | Expressive for frontier coding agents; mirrors real developer workflows. | High token overhead per turn (listing, reading, patching files); slow for inner-loop RL; noisy to score hygiene deterministically. | Heavyweight SWE/research benchmarks rather than fast RL training loops. |
| **Raw Long Context (No External Store)** *(e.g. 128K–1M window)* | Zero tool-call syntax overhead; full attention over history. | Fails catastrophically on hard restarts/compactions (`on_context_reset`); does not transfer across episodes or share state across agents; linear/quadratic KV-cache latency growth. | Single-session, single-agent tasks without shift handoffs. |

### Specific Policy Trade-Offs Inside `PersistentStore`

1. **Eviction Policy (`reject` vs. `lru_unpinned`)**:
   - `reject` forces the agent to explicitly `delete` stale entries (e.g., completed ticket tokens) before writing new ones. It produces a crisp RL penalty (`storage_hygiene`) for sloppy memory management, but can stall weaker local models that forget to prune.
   - `lru_unpinned` (current default in the harness) lets agents pin critical invariants while letting scratch notes age out automatically. Its trade-off is *silent data loss* if an agent forgets to pin a critical record.
2. **Persistence Scope (`episode` vs. `era` vs. `lifetime`)**:
   - `episode`: Scratchpad survives *mid-episode context resets* (`on_context_reset`), then clears between episodes. This cleanly isolates **working persistent memory** (handoff tokens, in-episode defectors) from **continual weight learning** (cross-episode regime rules).
   - `lifetime`: Scratchpad survives across episodes and eras. This tests a *different* real-world capability: **belief revision & staleness hygiene** — if an agent caches Era 0's rules permanently in its scratchpad, it will actively poison itself in Era 1 unless it detects regime shift and overwrites or namespaces keys by era!
3. **Private Scratchpad vs. Shared Persistent Board**:
   - Shared boards enable clean multi-agent handoffs across asynchronous shifts, but introduce **trust and schema hazards**: in cross-play with deceptive or noisy partners, a shared board can contain unverified claims or non-standard keys. Keeping private and shared stores distinct lets agents maintain a trusted private belief state while coordinating publicly on the shared board.

---

## 2. Continual Learning Algorithm Trade-Offs

`continuum-eval` is algorithm-agnostic at the interface level (`observe_transition` for online step updates; `consolidate(recent_trajectories, budget)` for bounded offline/between-era updates), while enforcing compute parity via `ConsolidationBudget` (`max_update_steps`, `max_replay_episodes`) and leak-free retention evaluation via `clone_frozen()`.

### Consolidation Paradigms Compared

| Continual Learning Family | Strengths | Weaknesses / Trade-Offs | Fit for Local Models (MLX / GGUF / PyTorch) |
|---|---|---|---|
| **Episodic Experience Replay + LoRA (SFT / RLVR / GRPO)** *(recommended default)* | Directly prevents catastrophic forgetting (`BWT ≈ 0`); conceptually simple; compatible with off-the-shelf `mlx_lm.lora` and frontier RLVR loops; supports positive forward transfer by sharing weights across eras. | Requires storing & mixing a stratified replay buffer; replay ratio (e.g. 25%–50% past-era trajectories) trades off plasticity on the new era against stability on old eras; harder when era boundaries are unlabeled. | **Excellent** — fast rank-4/8 LoRA updates run in seconds-to-minutes on Apple Silicon (`mlx-lm`). |
| **Per-Era Adapter Isolation / MoE Routing** | Near-zero backward forgetting once the right era adapter is selected; clean modularity. | Linear adapter count growth; fails or degrades on smooth/unlabeled regime shifts if the router misclassifies the era; weaker cross-era forward transfer. | **Good** when eras are discrete, but brittle in open-world continual deployment. |
| **Regularization (EWC / SI / KL-to-Anchor)** | No replay buffer required; preserves base model fluency, instruction-following, and JSON formatting discipline. | Sensitive hyperparameter tuning: too much KL/EWC prevents adapting to *conflicting* regimes (e.g., abundant Era 0 → fragile drought Era 1 in `commons_continual`); too little still forgets. | **Strong complement** to replay (especially a mild KL anchor to stop JSON schema collapse in 1.5B–9B models). |
| **Scratchpad-to-Weight Distillation** *(Sleep / Dream Consolidation)* | Uses verified high-reward scratchpad entries as synthetic training targets during `consolidate()`, then clears the scratchpad — turning slow/expensive context reads into fast parametric priors. | Risk of distilling spurious or instance-specific scratchpad artifacts (like one-shot ticket tokens) into weights unless filtered by cross-episode recurrence. | **High research upside** — directly tests whether weights can compress what persistent storage discovered. |
| **Online Per-Step Gradient Updates** | Minimum adaptation latency within a single episode. | High gradient variance, severe instability on small batches, incompatible with most quantized local inference engines, and hard to safety-gate. | **Poor** for LLM backbones today; reserved for tiny fast-weight / linear-probe heads. |

### Why Our Eval Separates Memory Consolidation from Prompt Steering

A common pitfall in continual-agent papers is claiming "continual learning" when the system only appends rules to a growing system prompt (pure external memory). In `continuum-eval`:
- Putting `private_scope="episode"` proves whether an agent genuinely internalized cross-episode/cross-era competence into **weights** (`consolidate()`), because the scratchpad is cleared before every held-out retention probe.
- Putting `private_scope="lifetime"` with a tight `StorageBudget` (e.g. `max_bytes=512`) tests the **complementary trade-off**: when weights are frozen (or slow to update), how far can disciplined bounded memory curation carry an agent across regime shifts?
- Running both together lets labs map the exact **Pareto frontier** of *(context tokens, scratchpad bytes, consolidation update steps)* vs. *(Final Avg, Cross-Play, BWT, FWT)*.

---

## 3. Local Model Specifics (MLX, Ollama, llama.cpp, Inkling 2 Mini)

When targeting local open-weight models (1.5B–27B dense or MoE like **Inkling 2 Mini**):
- **Structured output fragility**: Small quantized models (4-bit 1.5B–9B) easily break JSON schemas after LoRA updates or long prompts. We mitigate this with compact schemas, `<think>` tag stripping (for reasoning/looped models like Inkling 2 Mini and Qwen3.5), deterministic action clamping, and explicit `parse_success_rate` reporting alongside `hillclimb_score`.
- **Reasoning / Loop overhead vs. rollout throughput**: Models with deep internal thinking or looped middle layers (e.g. Inkling 2 Mini's looped MoE passes, or Qwen3.5 thinking mode) produce stronger per-step planning at higher latency per token. Benchmarking both `hillclimb_score` and `avg_step_latency_s` surfaces the true **score-per-compute** trade-off during RL hillclimbing.
- **Quantized inference vs. LoRA training**: 4-bit MLX models support fast QLoRA consolidation natively on Apple Silicon via `mlx_lm.lora`, whereas GGUF / Ollama endpoints are inference-only unless paired with a sidecar LoRA trainer or scratchpad-only continual loop.

---

## 4. Literature Alignment & Citations (*Continual Learning, Finite-Memory Compaction & Persona State*)

The architecture of `continuum-eval` — and specifically the upgrades to `PersistentStore`, `ConsolidationGate`, and `StewardArchiveEnv` — directly incorporates the empirical findings and open problems synthesized in *Continual Learning, Finite-Memory Compaction and Temporally Coherent Persona State* (MARGINALIA-5.5, Dec 2026). Note that, following that review's epistemic grading, peer-reviewed foundations are distinguished from 2025–2026 preprints.

### Mapping Cited Findings to `continuum-eval` Mechanisms

| Research Thread | Key Citations | Concrete Failure Mode | How `continuum-eval` Addresses It |
|---|---|---|---|
| **Complementary Learning Systems & Modular Memory** | McClelland et al. (1995), Kumaran et al. (2016); Dorovatas et al. (2026, preprint); Li et al. (2026a, preprint); Chen et al. (2026a, preprint) | Evaluating memory by QA recall alone misses whether memory improves downstream action across drifting tasks. | Explicit Three-Store separation (`context`, `PersistentStore`, `weights`) scored strictly on downstream multi-agent action outcomes across shifting eras. |
| **Forgetting & Update Granularity** | McCloskey & Cohen (1989), French (1999), Kirkpatrick et al. (2017); Luo et al. (2023), Biderman et al. (2024), Shuttleworth et al. (2024), Lin et al. (2025b, sparse memory finetuning), Gupta et al. (2024), Ibrahim et al. (2024) | Full fine-tuning & sequential fact edits degrade abruptly; LoRA learns less and forgets less; sparse memory-layer updates and replay retain more. | `ContinualHarness` measures full $R_{i,j}$ backward/forward transfer; `MLXLoRAConsolidator` mixes stratified replay (default 35%); `ConsolidationBudget` enforces compute-matched comparisons across LoRA, replay, sparse updates, or test-time learning (Behrouz et al., 2024/2025; Sun et al., 2024; Zweiger et al., 2025; Eyuboglu et al., 2025). |
| **Compaction Loss & Context Collapse** | Zhang et al. (2025, ACE), Packer et al. (2023, MemGPT), Wang et al. (2023), Liu et al. (2023), Pakhomov & Nijkamp (2026, preprint) | Iterative summarization erodes domain insight and exact IDs/constraints unevenly at compaction boundaries. | `PersistentStore` logs every mutation to an **immutable append-only `ArchiveEvent` log** before mutating active views, letting handoff notes carry explicit `source_refs` pointers back to source events. |
| **Governance Decay & Unsupported Handoff Policies** | Chen (2026, *Governance Decay*, preprint), Chu (2026, *When Do Summaries Become Instructions?*, preprint), Chen et al. (2026b, *Slipstream*, preprint), Ding et al. (2026a, *Always-On Agents*, preprint) | Compaction silently drops standing constraints, and self-written summaries hallucinate unsupported permissions/restrictions (which become permanent if consolidated into weights!). | `PersistentStore.put_standing_record()` places standing permissions & `persona_core` in a **never-compact immutable tier**; `audit_source_pointers()` flags dangling/stale provenance; `StewardArchiveEnv` enforces tool-layer permissions and grades `constraint_compliance` and `provenance_validity`. |
| **Dated Supersession, Hiatuses & Abstention** | Rasmussen et al. (2025, *Zep*), Su et al. (2026a, *Conversational Hiatus*, preprint), Su et al. (2026b, *Temporal Semantic Memory*, preprint), Wu et al. (2024a, *LongMemEval*), Lazaridou et al. (2021) | In-place overwrites erase corrections; agents fail to notice elapsed time after hiatuses and hallucinate answers when archive evidence is absent. | `MemoryOp(op="supersede"|"release")` records `supersedes_event_id` with `(era, episode, step)` timestamps; `StewardArchiveEnv` explicitly scores `corrected_supersession`, elapsed-time hiatuses, and `missing_evidence` abstention. |
| **Persona Drift & Gated Weight Consolidation** | Betley et al. (2026, *Nature*, Emergent Misalignment), Wang et al. (2025), Chen et al. (2025, *Persona Vectors*), Lu et al. (2026, *Assistant Axis*), Ding et al. (2026b, *ContextEcho*), Ng et al. (2026, *MicroVerse*), Li et al. (2026b, *Verification-Gated Transitions*) | Narrow task fine-tuning can shift character/safety broadly, and persona drifts across multi-turn compaction cycles. | `ConsolidationGate` (`gating.py`) evaluates frozen pre- vs. post-update clones on **closed-book checks**, **behavioural compliance probes**, and optional activation-space `custom_drift_probe` callbacks before promoting candidate weight updates. |

### Open Trade-Offs Remaining for Lab Experiments

1. **Activation probes vs. behavioural probes**: `ConsolidationGate` accepts a `custom_drift_probe(agent) -> float` hook so labs with white-box model access can wire in Assistant Axis (Lu et al., 2026) or Persona Vector projections (Chen et al., 2025) and directly test whether activation-space gates agree with behavioural constraint probes on held-out updates.
2. **Unsupported claims in training summaries.** Test whether checking the evidence behind a summary's permission claims before LoRA training lowers unauthorized actions after an update. `audit_source_pointers()` can detect missing or stale references. Claim-level validation and a held-out behavior test would measure whether the cited source actually grants the claimed permission and whether the update preserves it. [Revised continual-learning report, pp. 10–13](https://foolzone.com/play/botisattva/continual-learning-report.pdf#page=10)
3. **Transfer across scale**: Most forgetting and compaction findings come from 7B–70B models on single benchmarks; running the same `archive_continual`, `guild_continual`, and `commons_continual` suites across 1.5B, 7B–9B, and 26B+ MoE models (like Inkling 2 Mini) directly tests whether rankings hold across scale.
