# Design Specification: Hillclimbable Continual Multi-Agent Evaluation

## 1. What Makes a Multi-Agent Eval Hillclimbable During Training?

A diagnostic benchmark only needs to separate existing models once. A **training-grade hillclimbable eval** has stricter requirements:

1. **Programmatic, non-saturating verification**: Every episode emits both step-level shaping rewards and decomposed `[0, 1]` programmatic metrics. No LLM-as-judge variance or reward-model hacking in the inner RL loop.
2. **Disjoint procedural seed splits**:
   - `train`: `base_seed + seed_offset + ep`
   - `val_iid` / `retention`: `base_seed + seed_offset + 50_000 + ep`
   - `eval_cross_play`: `base_seed + seed_offset + 90_000 + ep`
3. **Self-play vs. Cross-play separation**: Multi-agent RL frequently overfits via fragile self-play conventions or implicit collusion. `ContinualHarness` always probes the focal agent (`agent_0`) against held-out scripted partner archetypes (`deceptive_promiser`, `greedy`, `conditional`, `noisy_handoff`, etc.) and weights `cross_play_avg` directly (`0.35`) in `hillclimb_score`.
4. **Leak-free continual retention probes**: After training on Era $i$, the harness calls `agent.clone_frozen()` and clones persistent stores before probing all eras $j \in \{0, \dots, E-1\}$. Evaluation rollouts never leak into replay buffers, weights, or live scratchpads.

## 2. The Three-Store Separation

`continuum-eval` treats memory and learning as three distinct, independently ablatable stores:

| Store | Lifetime | Budget / Constraint | Mechanism in `continuum-eval` |
|---|---|---|---|
| **Ephemeral Context** | Within one shift | Wiped on `on_context_reset()` | `Observation.messages`, agent working history |
| **Persistent Scratchpad / Shared Store** | Configurable (`none`, `episode`, `era`, `lifetime`) | `max_bytes`, `max_entries`, `max_pins`, eviction policy | `PersistentStore` + declarative `MemoryOp`s |
| **Continual Weights** | Lifetime across episodes & eras | `ConsolidationBudget` (`max_update_steps`, `max_replay_episodes`) | `observe_transition()`, `consolidate()` |

This allows labs to run clean controlled ablations — e.g., keeping `private_scope="episode"` so scratchpads solve *in-episode* shift handoffs while continual weights must carry *cross-episode* and *cross-era* knowledge, OR setting `private_scope="lifetime"` with tight byte limits (`max_bytes=512`) to test whether an agent can curate and prune long-lived notes without stale-rule pollution.

## 3. Anti-Goodharting & Threat Model

- **Out-of-bounds action exploits**: Environments deterministically clamp numeric inputs and reject invalid targets/protocols.
- **Zero-effort passivity exploit**: In `CommonsLedgerEnv`, harvesting `0` preserves stock (`end_health=1.0`, `survival_ratio=1.0`) but scores `0.0` on `welfare_ratio`, capping total score well below sustainable coordination.
- **End-of-episode strip-mining exploit**: `end_health` and hard collapse caps (`<= 0.40`) prevent greedy last-step depletion from outscoring stewardship.
- **Unbounded scratchpad dumping**: Strict byte/entry/pin budgets plus `storage_hygiene` penalize agents that blindly spam writes or fail to prune completed ticket entries.
- **Catastrophic forgetting hidden by current-era scores**: `hillclimb_score` uses `final_avg_score` across *all* eras plus `retention = clamp(1 + BWT, 0, 1)`, so overwriting past eras tanks the composite score even if current-era score is high.
