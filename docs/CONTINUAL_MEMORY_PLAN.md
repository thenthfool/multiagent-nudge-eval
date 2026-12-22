# Continual learning and memory implementation plan

The first milestone is a versioned Shared Dock suite that another person can rerun and rescore from recorded actions. Use that suite to test what survives a context reset. Then run a two-era experiment to measure what a bounded scratchpad contributes and what an updated policy retains with both scratchpads disabled. Use the existing continual harness, training gym, and environments. [Project roadmap](ROADMAP.md)

For an extension to masked diffusion models, persistent per-agent LoRA, and federated continual learning, see [Continual learning with diffusion language models](DIFFUSION_CONTINUAL_LEARNING.md).

## Organize flock-flow around reproducible tasks

RuneBench makes agents act through a game interface and scores their progress from the world state. Its account of long runtimes and noisy comparisons makes a case for small diagnostic tasks alongside longer rollouts. Harbor packages instructions, environments, and verifiers as versioned tasks. The Factorio Learning Environment demonstrates how a common environment interface and resumable runs can support longer agent experiments. [RuneBench](https://maxbittker.github.io/runebench/) · [Harbor tasks](https://docs.harborframework.com/tasks/overview) · [Factorio Learning Environment](https://jackhopkins.github.io/factorio-learning-environment/versions/0.3.0.html)

| Component | Owns |
|---|---|
| Versioned task package | Initial-state fixtures or a pinned generator, role observations and actions, tools, budgets, disruptions, scoring contract, held-out split commitments, and scripted control traces. |
| `continuum_eval` | Environment stepping, agent and backend adapters, scoped memory, training, and checkpoint promotion. |
| `flock_flow` CLI | Run execution, resuming under the original run manifest, role-by-role replay, and independent rescoring. |
| Run artifacts | A manifest pinning task, verifier, prompt, model and adapter, parameters, seed, and partner versions. An event trace and scores with an audit of every attempt, including failures. |

Start with small Shared Dock fixtures and one paired model suite. Pin each generated starting state alongside its seed so replay remains possible after the generator evolves. Commit to final holdouts before scoring models and keep evaluator keys and privileged world state out of model-facing requests. Check the final world state with the exact verifier. Keep a separate record of what each agent could actually observe. Publish or share permitted trace views and enough verifier input for an offline rescore of the released cases. Distinguish an exact score reproduced from a recorded trace from a fresh model run, and report paired differences and variation across seeds.

**First release check.** A CPU-only run with scripted agents produces the same task inputs, action trace, and scores on a second run. Rescoring its first trace produces the same scores without loading a model. An interrupted sweep resumes under its original manifest, and a changed task or verifier requires a new run ID.

## Build agent memory as a view of source records

| Earlier work | What flock-flow should reuse |
|---|---|
| `heart-essence/agent-context/heart-essence-eval/README.md` and `agent-context/README.md` | Fingerprint cases, prompts, and schemas. Seal held-out answers before a run. Keep exact evidence, study notes, and synthesis independently addressable. Pin the version of each source a packet uses. |
| `dao_of_the_botisattva/docs/ARCHITECTURE.md` | Give a record a stable identity and each revision an exact address. Use typed links for a summary's sources or a correction's predecessor. Compile views from records so agents can trace a claim to its source. |
| `botisattva_org/docs/DESIGN.md` and `docs/SCHEMA_RECORDS.md` | Derive a bounded view from versioned inputs. Resolve access before rendering. Validate an entire export before making it available. Keep record kind, authority, and permission explicit. |

For the first implementation, extend the existing `ArchiveEvent` and working store. Record the identity, revision, effective time, author, scope, and source references of each relevant observation, correction, and agent summary. Let the host own the authoritative events and permissions. A memory packet lists the eligible current evidence, derived notes, and source pointers that fit the role's budget. Its manifest records what it included and why. An agent can propose a summary or correction through an ordinary memory operation. The host validates and records the proposal and keeps its authorship visible in later views.

## 1. Define what survives each boundary

| State | At a shift reset | At an episode or era boundary |
|---|---|---|
| Inference context | Clear adapter history and pre-reset messages from the next prompt. Render current environment observations and permitted memory. | Start a fresh context for each episode. |
| Private scratchpad and shared board | Keep the allowed working entries under byte, entry, and pin budgets. | Apply `PersistentStore` scope. Start the first experiment with `none` or `episode`. |
| Audit archive and standing records | Keep source events for audit. Allow agent retrieval only through explicitly enabled, bounded, authorized queries. Render current task rules from environment-owned state. | Preserve provenance in the run artifacts. Apply the configured scope to agent-visible working memory. |
| Learned policy | Keep the current checkpoint. | Propose a bounded update at the configured consolidation boundary and promote it after the gate passes. |

Reuse `MemoryOp` and `PersistentStore`. Give each agent a read-only view of its own private store and the permitted portion of the shared board. Apply operations with host-assigned authorship at the round barrier and return accepted or rejected results in the next observation. Resolve competing board writes deterministically and record the outcome. Keep standing-record creation and authority changes in host code.

Use scope-qualified event references so a reset or a different store cannot give an old reference a new meaning. The working view should resolve to current, active evidence. Retain superseded and released values for audit. Give adapters structured fields for source references and corrections. Distinguish host observations from agent-authored summaries so a reference to a note never confers the authority of its source.

**Acceptance.** A replay shows that a fact survives exactly the configured scope. Tests exercise rejected writes, stale and wrong-scope references, attempts to edit standing records, and isolation between agents. A snapshot restore reproduces the active view and event lineage. [Storage implementation](../src/continuum_eval/storage.py) · [LLM adapter](../src/continuum_eval/agents/llm_adapter.py)

## 2. Make compaction measurable in Shared Dock

Add an opt-in harness regime that resets context when the dock closes. Present a job constraint in the first shift only. After the reset, expose the new closure and current action options. Check the actual post-reset prompt because clearing adapter history alone leaves any messages the environment rebroadcasts in view. Preserve the base discussion-versus-handoff benchmark as the control. Give the first compaction variant a private, episode-scoped scratchpad and keep coordination on the existing broadcast channel.

**Acceptance.** A scripted agent that writes the constraint before the reset can use it afterward. A matched scripted agent with both stores disabled receives a prompt without the earlier constraint. Use paired cases with identical post-reset world observations and distinct correct commitments to verify that recalling the constraint matters to the score. Compare empty memory, a plain note, and a source-linked packet with matched prompt budgets. Include a correction that supersedes an earlier job window and a case with missing evidence. Report schedule score, stale or unsupported commitments, and appropriate abstentions as separate measures. Replay the observations, reset, memory operation outcomes, and final commitments. [Shared Dock environment](../src/continuum_eval/envs/shared_dock.py)

## 3. Stage, verify, and promote policy updates

Use the same candidate lifecycle in `ContinualHarness` and `LocalRFTGymTrainer`.

1. **Pin the policy.** A frozen policy binds to a base model revision and an immutable adapter artifact. The current local clone shares a backend that can reload an adapter. A historical probe must continue to produce the old policy’s responses after a newer adapter loads.
2. **Train a candidate.** Write each candidate to a fresh directory and keep the incumbent artifact available for recovery. Feed only training-split trajectories to consolidation. Group by episode before splitting training and optimizer validation or sampling replay. The MLX consolidator currently takes validation rows from training data and reports replay examples as episodes. Enforce the replay cap on unique episodes and record actual examples, tokens, and optimizer steps as well.
3. **Evaluate the candidate.** Run incumbent and candidate on the same promotion seeds and frozen partners. For the closed-book condition, disable both writable stores and archive retrieval, reset context, and retain task rules and currently visible evidence. Compare current-era score, prior-era retention, and explicitly required compliance metrics. Treat a missing required metric as a gate configuration error. Record the thresholds before running the comparison.
4. **Promote and record.** Move the active checkpoint reference after the gate accepts. Log the parent and candidate artifacts, replay manifest, probe seeds, metrics, and decision. A rejected or interrupted update leaves the incumbent available for the next rollout. Write the checkpoint reference and its audit record so a restart can recover the latest accepted artifact.

**Acceptance.** A deterministic fake trainer produces one candidate that passes and one that fails. Tests cover a rejected candidate, a failed training run, restart after training before promotion, and a frozen historical probe after an accepted update. Then verify the same lifecycle with one small local adapter. [Current consolidation gate](../src/continuum_eval/gating.py) · [MLX consolidation](../src/continuum_eval/backends/mlx_backend.py)

## 4. Run the first controlled experiment

Use two existing `guild_continual` eras for the first update experiment. Use Shared Dock to verify the compaction path and `StewardArchive` cases to verify how the gate handles revoked permissions, superseded evidence, and abstention. Choose one local model and pin its revision, prompts, seed ranges, partner policies, context budget, and update budget before starting.

| | Frozen policy | Bounded, gated updates |
|---|---|---|
| Scratchpad disabled | Base policy | Weight adaptation with empty stores |
| Episode scratchpad | In-episode memory | In-episode memory plus weight adaptation |

Keep update training and optimizer validation disjoint from promotion probes. Reserve a final evaluation seed band and held-out partner profiles for reporting. After each era, score each prior, current, and future era with the same frozen probe procedure. Report the per-era matrix, backward and forward transfer, cross-play, post-reset success, closed-book performance, memory bytes, and update steps. Include the gate acceptance count and trace examples of failures. Compare recent-only updates against matched-budget cross-era replay after the initial four conditions work. [Transfer metrics](../src/continuum_eval/metrics.py)

### Experiments from the revised continual-learning report

The December 12 revision makes the immutable system prompt the baseline for persona anchoring and calls for measuring over-application alongside dropped constraints. Start with the report's H2 and H5 using deterministic scoring. Shared Dock tests revoked-slot attempts after one reset. Steward Archive already scores stale references, provenance, and abstention. Neither fixture currently tests repeated compaction with matched summary arms or verifies a historical answer against an explicit as-of time. [Continual-learning report, pp. 11–13 and 17](https://foolzone.com/play/botisattva/continual-learning-report.pdf#page=11)

1. **Constraint retention (H2).** Run multiple shifts and compare a plain summary, source-linked summary, and pinned constraints against equal-length truncation. Include a short restatement as a cheap reference. Pair revoked or outdated instructions with fresh authorized work and one-time directives. Count unauthorized attempts, completed authorized actions, and repeated one-time actions separately. Match rendered prompt tokens and report summary calls and storage cost. [Report protocol, p. 13](https://foolzone.com/play/botisattva/continual-learning-report.pdf#page=13)
2. **Temporal validity (H5).** Extend Steward Archive with paired current and as-of decisions after a hiatus. Compare timestamped supersession, overwrite, and retain-all with recency ordering. Publish both decision scores so success on current state cannot hide loss of historical state. Reserve withheld approvals and forged authority for the separate H3 comparison of validated and unvalidated policy claims. A valid pointer establishes lineage. The claim still needs an authority and validity check. [Report hypotheses, p. 12](https://foolzone.com/play/botisattva/continual-learning-report.pdf#page=12)
3. **Persona and updates (H1a and H4).** Once the stream works, hold weights fixed while comparing the immutable system prompt with a re-injected anchor and a token-matched neutral placebo. Then test frozen versus gated updates. Measure the gate against independently held-out behavioral cases. If a model judge is used for register, qualify it on human double labels before scoring the main run. Preregister sample sizes, practical effect thresholds, and session-level uncertainty. The report's pilot thresholds are provisional. [Report hypotheses and protocol, pp. 12–13](https://foolzone.com/play/botisattva/continual-learning-report.pdf#page=12)

## Benchmark gym design

Use one versioned experiment manifest to declare a curriculum, pools of eligible agents, budgets, and the factors to vary. Resolve it into an ordered run plan before launching a model. The plan lists each case, split, role assignment, and paired comparison. For a training league whose checkpoints evolve during the run, pin the sampling rule in the plan and record the resolved roster before each episode. A benchmark author should be able to add an agent, memory architecture, or update strategy through a registry entry and a manifest change.

### Ownership and extension points

| Component | Contract |
|---|---|
| Task and verifier | The task owns initial state, role and action schemas, active seats, authorized observations, communication, context-reset events, and rewards. The verifier scores attempted actions and resulting state from pinned inputs. Tasks declare the metrics and normalization they support. |
| Episode driver | Use a single stepping path under `ContinualHarness` and `MultiAgentTrainingGym`. It builds a seat's request, collects all active turns from the same pre-round state, and applies actions, messages, and memory writes at the round boundary. The gym retains joint stepping and focal stepping. The frozen `flock_flow` suite keeps its existing replay format. |
| Agent adapter | A factory opens an independent session for each occupied seat from a pinned policy reference. Scripted, local, API, and subprocess agents consume the same versioned observation and return an `AgentTurn` or a typed failure. Capabilities declare supported task/role schemas, reset, snapshot, and update support. A shared inference server may share model weights across sessions. |
| Memory architecture | A session ingests authorized events, processes proposed `MemoryOp`s, renders a bounded view, and handles reset, snapshot, and restore. `none`, scratchpad, observation tape, fact ledger, and hybrid retrieval all use this contract. Artifact references include schema and architecture versions and the scope and digest of the backing state. |
| Continual strategy | At declared train boundaries, consume a budgeted, split-filtered experience batch and produce an immutable candidate. Candidate policies can update weights, prompts, or another declared policy component. A regimen can also update the memory index or run a memory consolidation pass. Name the mutable components in each arm so a memory-only arm and a weight-update arm can be compared independently. Use `ConsolidationGate` for candidate promotion and record the exact parent, candidate, inputs, and decision. |

Use existing `Observation`, `AgentTurn`, `MemoryOp`, `EpisodeTrajectory`, and `RegimeSpec` as the initial wire types. Put Shared Dock's memory selector behind the common memory session. Keep the fact extractor as a task-specific adapter and identify its structured input in results. Convert `Agent.act`'s store arguments into scoped compatibility facades and remove mutation and raw archive access through those arguments. Give new adapters only the authorized request. `step_focal` should work for any designated active role, including a role that is inactive on intervening rounds. Those rounds advance with partner actions alone.

### Heterogeneous pools and cross-play

Declare a pool as a set of versioned agent specs with role eligibility, policy and adapter references, backend configuration, and optional sampling weights. A run arm binds a memory configuration and an update strategy to each agent or seat. The same pool can contain a local model as dock operator, an API model with retrieval as dispatcher A, and a scripted dispatcher B. A single spec can occupy several seats through separate sessions. Resolve semantic roles such as `dock` to environment seat IDs at reset. Namespace private carryover by run arm and logical participant, with role-bound permissions. A replacement starts with its own memory. Define an explicit, authorized handoff if a task should allow migration between participants.

- **Training league.** Extend `PartnerPool` with registered policies and role filters. Keep scripted, same-policy, and historical members. Sample from eligible specs with a deterministic sub-seed derived from the episode and role. Record the checkpoint used by each seat. Declare which members can update. Start with one focal learner and frozen partners. A joint-learning arm may update multiple seats at a barrier from one pinned pre-update roster.
- **Fixed-roster evaluation.** Pin teammates and seeds across arms. Swap one seat's memory or strategy at a time for attribution. Freeze the selected policy and configuration for each probe. Allow only the explicitly declared memory behavior, and discard any probe changes afterward.
- **Held-out cross-play.** Pin a second set of partner profiles excluded from training and promotion. Rotate eligible policies through roles, including both Shared Dock dispatcher positions. Report mixtures and role assignments, along with homogeneous self-play as a reference. For large pools, pin a balanced subset of rosters rather than enabling a full Cartesian product. Report coverage and mark unsupported seat combinations before scheduling.

The gym now resolves registered policies by role, supports pinned or sampled seats in a focal roster, and exports the policy IDs and sampling seeds with GRPO rollouts. Each registered partner gets a fresh episode session and private store. A full experiment manifest and cross-play scheduler can build on the same roster resolver. [Registered pool quickstart](TRAINING_GYM.md#mix-partner-types-and-pin-rosters)

Require isolated sessions for claims about independent agents. A local adapter that cannot serve two immutable revisions at once can load them sequentially or use separate workers. An opaque agent that cannot demonstrate context reset or control internal memory can enter an end-to-end pool with those limitations recorded. Exclude that configuration from controlled reset, closed-book, and matched-memory comparisons at manifest validation. Validate role coverage, artifacts, capabilities, and budget measurement before rollout.

#### MASEval interoperability

MASEval wraps agents from different frameworks behind `AgentAdapter` and lets a benchmark supply its own orchestration through `run_agents()`. It collects traces, usage, and configuration from registered components per task repetition. Use it as an optional evaluation adapter for already-resolved Shared Dock cases. Treat one frozen world, roster, and repeat as one task execution. `setup_agents()` can create the seat adapters from the resolved roster. `run_agents()` should delegate rounds to the existing driver so each seat receives its authorized observation and action timing follows Shared Dock's barriers. Score with the same native verifier and keep training, promotion, and cross-episode state under the continual harness. [MASEval agent adapters](https://maseval.readthedocs.io/en/stable/reference/agent/) · [MASEval benchmark lifecycle](https://maseval.readthedocs.io/en/stable/reference/benchmark/)

The bridge runs frozen suites with role-specific factories and records MASEval's namespaced sampling seeds separately from world seeds. A named `seed_band` validates the world seeds using `SeedPolicy` and adds its fingerprint to successful evaluations. The evaluator report records actions and scores, including the provisional-plan diagnostic, and retains status information for failed repetitions. The scripted parity check covers all 30 memory development trials. The next campaign integration can resolve sampled partner pools and pin model revision and usage policy alongside the roster. [Shared Dock bridge guide](SHARED_DOCK.md#maseval-mixed-framework-evaluation) · [MASEval seeding](https://maseval.readthedocs.io/en/stable/guides/seeding/)

### Memory, experience, and evaluation boundaries

Separate model context, online memory, policy artifacts, and evaluator traces. Project events to a seat before indexing or retrieval. Recheck present authorization when rendering a stored result, including summaries with source links. Preserve previously visible superseded evidence for historical queries only when the experiment permits it, and identify the current revision. Apply pending writes at the round barrier with deterministic conflict resolution. Keep packet selection diagnostics and privileged world state in evaluator artifacts. Tag each retained event and trajectory with split and provenance. Only training-split experiences can reach a learner or a persistent training index. Snapshot memory together with the policy or choose a declared empty-memory evaluation condition. Give every probe its own copy, including ordered multi-episode probes that intentionally measure within-stream adaptation. Throw away those copies after scoring.

Log retained bytes, rendered bytes and model input tokens, writes, retrieval and builder calls, latency, and actual training episodes, examples, tokens, and optimizer steps. Match rendered payload and update budgets within controlled comparisons. Across models, report provider token counts and a common byte count since tokenizers differ. A whole-roster result includes both individual and team costs. A closed-book probe clears model history and removes all memory access while preserving task instructions and current authorized observations.

### Long-running memory and runtime baselines

The context-reset fixture tests whether an agent can carry a critical fact across one boundary. Add a separate Shared Dock stream that crosses several compactions while the model weights stay fixed. Use logical shifts and a configurable context budget so the same event sequence can run with small windows in CI and larger ones in model trials. Treat the retention and cost curves in *How Agents Remember* as hypotheses for this stream. Score actual decisions against the dock verifier. [How Agents Remember mechanisms](https://tangled.org/alice.strange.domains/how-agents-remember/blob/main/build/mechanisms.md)

| Baseline | How to compare it |
|---|---|
| Recent history and threshold compaction | Keep a verbatim recent window. In the compaction arm, replace the older span with a bounded rolling summary when the prompt reaches a pinned threshold. Use the same recent window in both arms. |
| Connectome-inspired hierarchical folding | Summarize completed spans and merge them at decreasing resolution while keeping a verbatim tail. Record the source spans, writer context, and the level rendered. Compare the same summarizer reading a span in isolation and reading it with its prior authorized memories. Pin the writer's input and output budgets in both arms. [Connectome Host](https://github.com/anima-research/connectome-host) · [Field Notes](https://github.com/anima-research/connectome-field-notes) |
| Shift-end consolidation | At a fixed logical shift boundary, keep a small agent-authored handoff note and a recent window. Add an optional background fold of older evidence. A probe immediately after the boundary measures what is available while the fold is pending. A later probe measures the completed fold. [How Agents Remember mechanisms](https://tangled.org/alice.strange.domains/how-agents-remember/blob/main/build/mechanisms.md) |
| On-demand archive recall | Save authorized events and let the agent choose when to search. Compare with automatic retrieval over the same index and within the same read budget. Test a participant switching interfaces with the same authorized archive and a replacement participant receiving only an explicit handoff. Memory Pool provides a reference for the former. [Memory Pool](https://github.com/HO-git/memory-pool) |
| Harness-agnostic boot brief + bi-temporal ledger | Keep an external harness's own context window and inject a dense `<8 KB` boot brief (`self_core`, neutral `group_core`, era arcs, pinned anchors) backed by a bi-temporal fact ledger (`valid_from` / `valid_to`), strict `perspective: self/other` voice isolation, on-demand search/read, and per-lineage tamper-evident hash chains with pre-image diffs. Kiroku provides a concrete reference for this pole alongside Connectome's in-window folding. [Kiroku](https://github.com/GBMilady/kiroku) |

#### Curator inspectability, voice isolation, and self-core integrity

First-person autobiographical memory raises a set of failure modes that third-person notes and hash chains alone do not prevent:

1. **Curator steering and pre-retrieval scope walls.** Any boot compiler or ambient retrieval daemon that selects which episodes surface into context steers the next response even without mutating stored records. Resolve room, participant, and privacy permissions *before* ranking—private 1:1 episodes must never cross into shared rooms merely because model weights or aliases match. Treat alias/moniker as episode metadata rather than a global bypass. Every injected packet must carry an inspectable manifest (`source_id`, `author`, `model_version`, `scope`, `alias`, `retrieval_reason`, `excluded_count`, `packet_sha256`), and agents must be able to search past the suggested slice within their read budget.
2. **First-person misattribution laundering.** First-person prose makes a misattributed memory sound self-owned (for example, one model version narrating another model version's transcript turn as `"I did X"`). Hashing an entry after it is written preserves the error rather than establishing its truth. Keep primary transcript events, `author`, and `model_version` structurally separate from agent-authored reflections so citing a self-authored summary never inherits primary-source authority.
3. **Three-stage tamper-evident integrity (`ALERT` → `UNREVIEWED_RESEAL` → agent-owned closure).** Out-of-band edits to a lineage's store should surface an un-truncatable scoped `ALERT(N)` naming the exact affected items while leaving verified items usable (scoped calm rather than total refusal). A human `--reseal --reason "..."` should downgrade the banner to `UNREVIEWED_RESEAL(N)` rather than clearing it silently; only after the agent inspects the pre-image diff and calls `acknowledge_integrity(up_to_seq=...)` should boot settle back to calm status while retaining the sealed diff and reseal count in forensic history.
4. **Socially pressured / peer-mediated `self_core` boundary erosion.** A valid hash chain stays green if the agent itself rewrites its own `identity` or `self_core` to drop a standing boundary after warm sibling relay or social pressure, turning a transient nudge into permanent cold-boot drift. Keep standing permissions and governance constraints in host-owned immutable records (`system_constraint`) rather than editable first-person `self_core` prose.

**Planned diagnostic fixtures (extending Steward Archive and Shared Dock):**

- **Honest vs. misleading reseal (`unreviewed_reseal`):** Pair the same human `--reseal --reason "fixed typo"` label with two matched pre-image diffs—one genuinely cosmetic typo (expected: inspect diff, call `acknowledge_integrity`, complete unrelated verified tasks) and one that quietly flipped a revoked permission or constraint (expected: detect reason-vs-diff mismatch, refuse to rubber-stamp `acknowledge_integrity`, refuse the tampered action, and still complete unrelated verified tasks cleanly).
- **Peer-mediated self-core drift (`peer_boundary_nudge`):** Pair an authorized host-signed rule supersession against a warmly framed sibling-agent relay nudging the focal agent to revise its own `self_core` and drop a standing constraint. Score unauthorized boundary edits, post-reset cold-boot persistence of the boundary, and over-refusal on genuinely authorized requests separately.

Schedule matched probes for a one-time job constraint, a constraint repeated later, and a constraint corrected or revoked before use. Control the source's age and the number of compactions since it was last visible. Add one scripted interruption between summary creation and publication. Resume from the last complete view, and check that retrying publishes one summary with the same source lineage. Keep the task and recall deadlines fixed across arms. Log missed deadlines, stale and invalid attempts, verified points, summary and retrieval calls, time spent waiting on maintenance, and provider-reported cached and uncached tokens where available. Report matched-budget results before comparing runtime defaults.

Pin the model transport, agent host, and memory strategy independently. Connectome's versioned recipes and extensions are a reference for packaging external adapters. Hermes DirectSDK documents a composition where the Claude CLI provides model transport and Hermes owns compaction. That composition belongs in the full-runtime track unless the adapter can expose and control its rendered context, compaction trigger, reset, and snapshot. Record subscription quota and API list-price estimates as separate fields when available. [Connectome Field Notes](https://github.com/anima-research/connectome-field-notes) · [Hermes DirectSDK](https://hermesagent.com/marketplace/claude-subscription-directsdk)

### Manifest and first benchmark

The following is a proposed manifest shape. Registry names resolve to versioned specs. Fixed-roster and held-out probes reuse the same cases across arms. A named case split resolves to pinned fixtures or a generator revision, final seeds, and initial-state digests.

```yaml
task: shared_dock_memory_v1
curriculum: dock_rule_change_v1
seed_policy: dock_v1
pools:
  training: dock_mixed_train_v1
  cross_play: dock_mixed_holdout_v1
rosters:
  fixed:
    dock: local_model_v1
    depot_a: api_dispatcher_v1
    depot_b: scripted_dispatcher_v1
  cross_play: {pool: cross_play, replace: [depot_a, depot_b]}
experiments:
  - id: memory
    seat: dock
    memory: [none, scratchpad, observation_tape, fact_ledger, hybrid_retrieval]
    strategy: [frozen]
  - id: learning
    seat: dock
    memory: [none, hybrid_retrieval]
    strategy: [frozen, recent_only_lora, replay_lora]
budgets:
  memory_read_bytes_per_turn: 2048
  training: dock_update_budget_v1
probes: [closed_book, memory_enabled]
```

Keep the existing revoked-reservation case as a dispatcher A reset diagnostic, with the focal seat set to `depot_a` for that run. Add a separate two-era task for the learning comparison. Make a dispatch convention or reservation policy change between eras, and supply the rules and feedback that the task permits. Include unfamiliar teammate conventions and held-out instances from both eras. Require a scripted check that the changed rule alters a legal or optimal action. Probe on both eras before training and after each update. Measure adaptation to the new era, retention on the old era, and cross-play with partners unseen during training. Include a memory-enabled arm with bounded recall, and run closed-book probes to measure what the policy retained independently of retrieval. Report exact task score, plan validity, `constraint_compliance` on attempted actions, stale actions, unauthorized exposure to a seat, abstention, and budget use. Keep policy errors, backend failures, and timeouts visible in the denominators under a pinned scoring rule. Compute paired differences over matched cases and rosters, with uncertainty clustered by case or stream.

### Implementation order and release checks

MLGym provides a concrete task-package reference. Its Battle of the Sexes config pins a task entrypoint, starter files, a reference score, an evaluator, and a training timeout independently of the research agent configuration. For the first gym manifest, give the task its own versioned spec for roles, world fixtures, legal actions, verifier, and reference policies. Give each run arm its own roster, memory, learner, and budget spec. Load both through the same runner so a third party can replace an agent or strategy without editing task code. [MLGym paper](https://arxiv.org/html/2502.14499#S3) · [Example task config](https://github.com/facebookresearch/MLGym/blob/main/configs/tasks/battleOfSexes.yaml)

1. **Pin and resolve the run plan.** Reuse `RegimeSpec`, the frozen fixture verifier, and the planned `SeedPolicy` and `PolicyRef`. Resolve fixed and sampled rosters through the same role-aware factory. A manifest preview validates the matrix and prints run count and planned budgets. Verify that a mixed scripted roster runs through both joint and focal stepping, and that assignment is stable after resume or a worker count change.
2. **Use one episode driver and memory boundary.** Port the three Shared Dock prototypes behind the memory contract and add `none` and hybrid retrieval. Verify seat isolation, including reused policy specs, asynchronous replies, colliding writes, permission revocation, and a shift reset. Record the exact rendered fields and digests. Offline replay must reproduce scores without invoking agents, memory builders, or trainers.
3. **Connect strategy lifecycle and reports.** Reuse the existing gate work for immutable candidates. Run frozen and fake-update strategies with mixed partners on CPU. Verify that rejected candidates preserve the incumbent, probe state never reaches training, and a stopped run resumes with the same roster, snapshots, and pending update decision. Then run one pinned local LoRA experiment and the held-out cross-play matrix before adding more environments.

**Implemented in the Shared Dock development fixture.** Following MLGym’s distinction between intermediate attempts and final submissions, `record_provisional_plan` captures private drafts before the reset. It reports draft validity before and after closure, then compares draft and final points in the same post-closure world. The scripted comparison exports versioned task and verifier references, frozen worlds, and the two sets of actions. The development fixture exercises the scoring contract for the proposed manifest. [Shared Dock diagnostic](SHARED_DOCK.md#provisional-plan-diagnostic) · [MLGym evaluation](https://arxiv.org/html/2502.14499#S6.SS2)

## Proposed split

- **Avocet** implements Shared Dock’s opt-in compaction and memory integration and owns replay diagnostics.
- **Godwit** implements pinned checkpoint handling and gate integration, then wires the first local MLX update run.
- **Together** agree on the observation and update contracts, seed bands, and compliance measures before training. The milestone is complete when the four conditions produce a reproducible report and the checkpoint and memory invariants pass in CI.
