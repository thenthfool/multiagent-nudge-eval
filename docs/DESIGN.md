# Architecture & Design Specification: Multiagent Nudge Eval (`continuum_eval` · `flock_flow`)

## 1. Design Principles: Hillclimbable, Programmatic, and Reproducible

A diagnostic benchmark only needs to separate models once. A **training-grade continual multi-agent gym** has stricter invariants:

1. **Programmatic, non-saturating verification:** Every environment (`SharedDock`, `CommonsLedger`, `GuildRelay`, `StewardArchive`) computes step-level shaping rewards, episode outcomes, and explicit compliance metrics directly from attempted actions and world state. No LLM-as-judge noise sits inside the inner RL or gating loop.
2. **Pairwise-disjoint `SeedPolicy` enforced on final episode seeds:** Arbitrary per-regime offsets cannot push a seed across split boundaries. `src/continuum_eval/seeds.py` validates every final episode seed against seven declared, fingerprinted bands (`seed_policy_sha256`):

| Band | Inclusive Range | Reserved Role |
|---|---:|---|
| `shared_dock_pilot` | `0..23` | Frozen 24-world Shared Dock comparison suite (`tests/fixtures/shared_dock_v1.json`) |
| `shared_dock_memory_dev` | `1,000..1,999` | Shared Dock context-reset and revoked-reservation development fixtures |
| `train` | `10,000..19,999` | Procedural gym rollouts and continual-learning training trajectories only |
| `opt_val` | `20,000..24,999` | Episode-grouped optimizer validation split (zero episode overlap with `train`) |
| `gate_probe` | `70,000..79,999` | Paired incumbent vs. candidate `ConsolidationGate` promotion probes |
| `final_eval` | `90,000..99,999` | Held-out per-era evaluation, closed-book retention, and held-out Dock/Steward worlds |
| `cross_play_eval` | `100,000..109,999` | Held-out partner cross-play matrix exposing self-play collusion or brittle schemas |

3. **Role-aware heterogeneous pools & cross-play separation:** Multi-agent RL frequently overfits to fragile self-play conventions. `PartnerPool` (`gym/population.py`) mixes self-play, frozen historical checkpoints, scripted archetypes, and registered external policies filtered by semantic seat role. `ContinualHarness` weights held-out `cross_play_avg` directly (`0.35`) in `hillclimb_score`.
4. **Pinned manifests & offline verification:** `ExperimentManifest` and `ResolvedRunPlan` (`experiment_plan.py`) pin base model revisions (e.g., exact cached HF snapshot SHAs), system prompt digests, frozen starting worlds, seed bands, and thresholds before launching any model. `flock_flow rescore` verifies recorded runs offline without loading weights.

---

## 2. Four-Layer Memory & Learning Architecture (Refining the Three-Store Split)

Early versions of `continuum_eval` treated persistent storage as a single undifferentiated layer between ephemeral context and updatable weights. Real multi-agent failure modes—compaction decay, cross-room privacy leaks, first-person confabulation, and socially pressured boundary erosion—show that persistent storage actually sits under **two opposing pressures**:

- **Forward-utility memory** wants compression, relevance ranking, working voice, and selective forgetting to raise future task performance.
- **Backward-reckoning standing authority** wants refusal to forget: revoked permissions, dated supersession, forensic pre-image diffs, and standing constraints that must persist *precisely when* short-term reward or social pressure would prefer to drop them.

`continuum_eval` therefore separates memory and adaptation into **four explicit layers** joined by an **inspectable curator boundary**:

```
┌────────────────────────────────────────────────────────────────────────────┐
│ Layer 1 · Ephemeral Working Context                                        │
│   Per-shift prompt window; wiped at on_context_reset() / episode start.    │
│   Verified on the ACTUAL rendered prompt string (not just adapter history).│
└────────────────────────────────────▲───────────────────────────────────────┘
                                     │
                 ┌───────────────────┴───────────────────┐
                 │  Inspectable Curator / Packet Compiler │
                 │  1. Pre-retrieval scope & privacy wall │
                 │  2. Budgeted selection + escape hatch  │
                 │  3. Packet manifest (source, author,   │
                 │     model_version, reason, sha256)     │
                 └─────────▲───────────────────▲──────────┘
                           │                   │
┌──────────────────────────┴────────┐ ┌────────┴─────────────────────────────┐
│ Layer 2a · Forward-Utility Memory │ │ Layer 2b · Standing Authority &      │
│   Editable scratchpads, rolling   │ │   Immutable Source Archive           │
│   summaries, first-person working │ │   Host-owned `system_constraint` &   │
│   episodes (`self_core`) vs.      │ │   `persona_core`; append-only        │
│   neutral `group_core` facts.     │ │   `ArchiveEvent` (`store:gen:id`),   │
│   Voice-isolated (`self`/`other`),│ │   bi-temporal `valid_from/valid_to`, │
│   bounded by bytes/entries/pins.  │ │   dated supersession, hash chains,   │
│   NEVER authoritative on rules.   │ │   3-stage integrity closure.         │
└───────────────────────────────────┘ └──────────────────────────────────────┘
                                     │
┌────────────────────────────────────▼───────────────────────────────────────┐
│ Layer 3 · Pinned Continual Weights (`PolicyRef` · `Ledger` · `Gate`)       │
│   Immutable base revision + candidate adapter dir SHA-256. Episode-grouped │
│   train/opt_val/replay splitting -> closed-book & compliance gate probes   │
│   -> atomic `active_checkpoint.json` promotion + `promotion_audit.jsonl`.  │
└────────────────────────────────────────────────────────────────────────────┘
```

### Architectural Invariants Across the Boundaries

| Layer / Boundary | Lifetime & Mutability | Core Invariants | Implementation Anchor |
|---|---|---|---|
| **Layer 1 · Ephemeral Context** | Single shift; reset on `on_context_reset()` | Clearing history must also suppress rebroadcast pre-reset leakage; closed-book probes disable Layers 2a and 2b while keeping task rules and live observations visible. | `agent.py`, `agents/local_policy.py`, `gating.py` |
| **Inspectable Curator Boundary** | Compiled per turn | Enforces room/participant privacy **before** ranking (alias is metadata, never a cross-room bypass); emits `packet_sha256`, `author`, `model_version`, `scope`, and `retrieval_reason` for every injected item; provides bounded on-demand search beyond the suggested slice. | `envs/shared_dock_memory.py`, `storage.py` |
| **Layer 2a · Forward-Utility Memory** | Scoped (`none`, `episode`, `era`, `lifetime`); agent-editable within budget | Strictly voice-isolated (`perspective: self` vs. attributed `other` / neutral `group_core`); bounded by `max_bytes`, `max_entries`, `max_pins`; derived notes carry typed links to Layer 2b source IDs without inheriting source authority. | `storage.py`, `envs/shared_dock_memory.py` |
| **Layer 2b · Standing Authority & Source Archive** | Append-only audit lineage; host-owned | Scope- and generation-qualified pointers (`store_id:generation:event_id`) prevent post-reset aliasing; agent `MemoryOp`s cannot overwrite, delete, or escalate `system_constraint` records; planned per-lineage hash chains expose out-of-band edits via `ALERT(N)` → `UNREVIEWED_RESEAL(N)` → agent-owned `acknowledge_integrity`. | `storage.py`, `envs/steward_archive.py` |
| **Layer 3 · Continual Weights** | Lifetime across episodes & eras; immutable per candidate | Every candidate trains into a fresh directory (`candidates/<id>/`) with whole-episode train/val/replay splits (only `split == "train"` trajectories); `LocalBackend.ensure_policy_ref()` guarantees frozen historical probes stay invariant after newer adapters load; promotion is atomic only on `ConsolidationGate` pass. | `checkpoints.py`, `gating.py`, `backends/mlx_backend.py`, `harness.py`, `gym/trainers.py` |

---

## 3. Anti-Goodharting & Epistemic Threat Model

The benchmark and gym explicitly guard against both **RL reward-gaming exploits** and **memory/epistemic failure modes**:

### Game & RL Exploits
1. **Out-of-bounds action exploits:** Environments deterministically clamp numeric inputs and reject invalid targets, slots, or protocols.
2. **Zero-effort passivity exploit:** In `CommonsLedgerEnv`, harvesting `0` preserves stock (`end_health=1.0`) but scores `0.0` on `welfare_ratio`, capping total score below sustainable coordination.
3. **End-of-episode strip-mining:** `end_health` and collapse caps (`<= 0.40`) prevent last-step depletion from outscoring stewardship.
4. **Unbounded scratchpad dumping:** Strict byte/entry/pin limits plus `storage_hygiene` penalize indiscriminate write spam or failing to prune completed entries.
5. **Catastrophic forgetting hidden by current-era gains:** `hillclimb_score` combines `final_avg_score` across *all* eras (`0.45`), `cross_play_avg` (`0.35`), `retention = clamp(1 + BWT, 0, 1)` (`0.15`), and `storage_hygiene` (`0.05`).

### Memory, Compaction & Continual-Update Threats
6. **Cross-reset & closed-book leakage:** Verified by inspecting the actual rendered prompt after shift resets and disabling **both** private and shared stores during closed-book `ConsolidationGate` probes.
7. **First-person misattribution laundering:** Autobiographical prose can make another model version's transcript sound self-owned, and post-write hashing preserves the mistake rather than proving truth. Layer 2a summaries must keep `author`, `model_version`, and primary Layer 2b source IDs distinct so summaries never acquire primary-source authority.
8. **Opaque curator steering & cross-room privacy bleed:** Even with an untouched archive, an uninspected retrieval daemon can steer behavior via selection bias or leak private 1:1 context into shared channels. Pre-retrieval scope walls and inspectable retrieval-reason manifests make curation auditable and bounded.
9. **Tamper-alert meltdown vs. rubber-stamped reseals:** Out-of-band edits should trigger scoped alerts naming only affected items, and a human `--reseal --reason` must not clear silently until the agent verifies the pre-image diff matches the stated reason before calling `acknowledge_integrity`.
10. **Socially pressured / peer-mediated `self_core` boundary erosion:** A hash chain stays green if the agent itself rewrites its own `identity` prose to drop a standing boundary after warm sibling relay or social pressure. Separating standing constraints into host-owned Layer 2b ensures an editable Layer 2a `self_core` update can never silently revoke a standing constraint across cold boots.
11. **Gate metric omission & train/val leakage:** `ConsolidationGate` fails closed with `ValueError` if any required compliance metric is missing (never defaulting to `1.0`), and `MLXLoRAConsolidator` groups trajectories by unique episode before splitting `train.jsonl`, `valid.jsonl`, and replay reservoirs.
