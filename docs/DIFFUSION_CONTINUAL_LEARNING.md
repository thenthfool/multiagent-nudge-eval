# Continual learning with diffusion language models

Research notes arising from Diffuse Dream, the Flock Flow experiments, and the discussion of Constructor's CLA-1. The experiments below are proposals.

## Research question

Can agents acquire transferable skills from their own experience and their peers through persistent updates to a masked diffusion language model? Can a population of such learners develop complementary skills while maintaining the ability to revise beliefs and coordinate as circumstances change?

The initial experiment uses an open-weight diffusion model, a small persistent LoRA adapter for each learner, and existing Flock Flow environments with programmatic scores. A longer-term architecture could learn directly from bytes and other sensor modalities using multiscale recurrence and diffusion-based generation.

## A minimal continual learner

Freeze the backbone and train low-rank updates to selected linear layers, with effective weight `W = W0 + (alpha / rank) * B @ A`. Initialize one adapter per learner from the same base checkpoint. Preserve the adapter and optimizer state between consolidation calls when the experiment specifies continuous optimization. Pin an immutable policy artifact for every evaluation.

1. Generate an action or message using masked diffusion conditioned on the agent's authorized observation and current memory view.
2. Execute the action and collect the observed outcome, peer feedback, and verifier score. Store role-visible traces with provenance and episode identifiers.
3. Construct examples from observed transitions, successful actions, or independently verified corrections. Failed trajectories can supply prediction targets and corrective training pairs. Keep prompts and conditioning observations visible when training a conditional policy.
4. Sample a diffusion noise level, mask the target response or predicted observation, and optimize the model's native weighted masked reconstruction loss through the LoRA parameters. Use fresh masking patterns for replay examples.
5. Stage and score the candidate on the existing promotion suite. Retain the accepted adapter for subsequent episodes. Preserve the previous artifact for comparisons and recovery.

This puts learning at the episode or consolidation boundary initially. Within-stream updates and learning after every observation are subsequent variants. Diffusion iterations refine predictions within a generation, recurrent state carries transient information over time, and parameter updates change subsequent generations.

### Retaining knowledge

Use a bounded training budget and compare the following losses:

`L = L_new + lambda_replay * L_replay + lambda_distill * L_distill`

- `L_new`: the diffusion loss on new observations and validated actions or corrections.
- `L_replay`: the same diffusion loss on a bounded set of earlier experiences.
- `L_distill`: divergence between the current learner and an immutable earlier policy on masked reconstruction states sampled from still-valid experiences. The teacher and student receive identical conditioning and corrupted targets.

Replay should sample complete episodes before deriving examples, with a mixture of recent, earlier, and rare experiences. Keep optimizer validation, promotion probes, and final evaluation separate. Superseded rules require appropriate historical conditioning or exclusion from current-policy retention constraints. A small rank limits trainable parameters and storage but can still experience interference, forgetting, saturation, and loss of plasticity.

For learning from scalar rewards, start with supervised fine-tuning of successful or corrected actions. Later investigate a diffusion-compatible policy-gradient objective such as d1. A standard autoregressive completion loss or per-token likelihood approximation may be inappropriate for a masked diffusion backend.

## First Flock Flow experiment

Use the existing [continual-loop example](../examples/llm_continual_loop.py), `LLMAgentAdapter`, `ContinualHarness`, and the [candidate promotion plan](CONTINUAL_MEMORY_PLAN.md#3-stage-verify-and-promote-policy-updates). Replace the toy `consolidate(trajectories, budget)` implementation with a model-specific trainer exposing the same interface. The initial integration should support one model, one small LoRA configuration, and the native diffusion loss. The current toy example changes handcrafted policy state and provides an interface smoke test.

Use Guild Relay or Shared Dock across two or more nonstationary eras. For Shared Dock, vary the schedule, partner policies, and closure patterns across episodes. A useful update should improve the choice of commitments on unseen schedules while continuing to respect current constraints. A context reset with empty stores helps identify capabilities retained in the adapter.

| Condition | Persistent learning mechanism |
| --- | --- |
| Frozen diffusion policy | Fixed pretrained weights |
| Recent-only LoRA | Persistent adapter trained only on new examples |
| Replay LoRA | Persistent adapter with a bounded cross-era buffer |
| Replay + distillation LoRA | Persistent adapter with old-policy targets on still-valid tasks |
| Autoregressive comparison | Apply comparable adaptation conditions to an autoregressive model |

Evaluate before updates, after each consolidation, and on reserved final worlds. Match learning-example and compute budgets where practical, and report any remaining model size or training-data differences. Measure acquisition speed, forward and backward transfer, cross-play with held-out partners, closed-book performance, correct response to rule revisions, action validity, diffusion sampling steps, training FLOPs or wall time, and adapter size. Treat online training and inference budgets separately. Preregister holdouts and record model revision, mask schedule, sampling policy, adapter parent, replay episode IDs, optimizer state, and random seeds.

## From individual to collective learning

Keep the same evaluation stream while varying how independently evolving agents share what they have learned.

| Sharing condition | What crosses between learners |
| --- | --- |
| Independent | Ordinary actions and communication only |
| Shared experience | Authorized and verified demonstrations or corrected traces |
| Shared library | Scoped reusable procedures with evidence and validity conditions |
| Federated | Periodic aggregation of compatible learned parameter updates |
| Common policy | All roles use an explicitly shared adapter as a control |

Start with the shared-experience condition. Evaluate whether transfer improves individual learning and collective outcomes, with different partner capabilities, specialized roles, and held-out tasks. Parameter aggregation requires compatible base weights and attention to adapter factorization. Averaging the factors `A` and `B` separately does not in general average the effective low-rank updates; aggregate effective deltas and compress back to the rank budget if that is the intended operation. For heterogeneous models, share demonstrations, predictions, or testable skills.

The longer-term goal is groups of agents with diverse bodies, localized observations, and specialized expertise that learn to build and repair physical structures together. This makes the world itself a source of feedback and grounds the study of collective learning in measurable outcomes.

### A turn of free time: the weaving workshop

Imagine a little common workshop with reeds, fixtures, and scraps of partially woven structures. Agents can make prototypes, take them apart, show a neighbor a technique, write a note, or simply observe. A workshop turn has a fixed interaction and compute budget and no assigned construction target or discovery quota. Participants choose whether and how to use that time.

Begin with a symbolic weaving environment that can be scored deterministically. The world consists of strips crossing a grid, with alternating over-under relations and explicit end anchors. Roles have different local observations and actions, such as positioning long strips, weaving crossings, or testing the connectivity of a finished patch. A local repair may improve a damaged patch while creating a conflict farther away. Only the simulator can establish whether a proposed technique works. Give agents a simple way to copy a prototype or share a compact sequence of actions together with its observed outcome and applicability constraints.

Compare three equal-budget workshop conditions before an unfamiliar collective construction task:

| Condition | How participants spend workshop time |
| --- | --- |
| Assigned practice | Complete a prescribed collection of repair exercises. |
| Free exploration | Choose any permitted workshop activities, including observing or resting. |
| Free exploration and a shared library | Choose activities and voluntarily contribute or reuse verified demonstrations. |

Run frozen-policy and persistent-adapter versions of these conditions. Select downstream test structures independently of the exploration trajectories. Measure the diversity and reproducibility of discovered techniques, transfer to unfamiliar structures, spontaneous reuse of peer discoveries, and subsequent repair performance. Record compute and communication spent, including unused time. Do not give agents advance access to downstream tests or score the supposedly unassigned turns on a hidden discovery objective. The study asks whether unassigned time produces useful discoveries as a consequence of exploration, while retaining the possibility that agents spend their time in other ways.

The experimental hypothesis is that a heterogeneous population can make complementary discoveries and transfer them through verified examples. A beautiful outcome would be a small technique discovered by one learner during free time that becomes useful to another learner with different capabilities, eventually helping the flock repair a much larger structure. A negative result would also teach us how much useful exploration depends on task scaffolding, representation, or the learning mechanism.

#### A tiny constraint-based repair world

An abstract first fixture can use a rectangular grid of binary crossings. Interpret 0 and 1 as the two over-under states. Neighboring crossings must alternate along each strip. One fixed corner anchors the orientation. A verifier counts equal adjacent bits and wrong fixed anchors. This is a symbolic local-consistency model of a plain weave; physical stability, tension, and material contact remain separate future mechanics.

I checked a 6-by-6 fixture by exhaustive evaluation of every allowed single-cell flip. Start with the alternating grid `x[i,j] = (i+j) mod 2` and invert its interior 2-by-2 patch at rows and columns 2–3 (zero-based). It creates exactly eight violated neighbor constraints. No single flip reduces the total. Flipping two neighboring cells in that patch together reduces the violations from eight to six. Flipping all four repairs the grid completely. Flipping the four cells sequentially yields the violation counts `8, 8, 6, 4, 0`, so a neutral first action followed by coordinated repair is also effective.

This is a small, demonstrable credit-assignment problem: an agent that only accepts immediate strict improvements can stall despite an available repair. Give agents local views and distinct sets of editable crossings. Compare independent greedy edits, independent edits that can traverse plateaus, and peer suggestions that propose compatible patches. For the latter, a proposed repair includes its cell set, anticipated change in violations, and observed boundary conditions. Stage multiple compatible edits at a round boundary, check the joint result with the verifier, and log individual and joint credit. Use the anchored alternating grid as an exact solution for initial fixtures.

Vary the size, shape, overlap, and position of damaged regions on held-out grids. A learned repair procedure should transfer across these variations and role assignments. Compare hints communicating a useful action, a boundary condition, or a reusable patch-repair procedure. This gives the free-time workshop a concrete kind of discovery to test, including evaluating whether experience with small repairs helps a new learner on larger ones. Keep plateau exploration as an independent baseline so any gain from sharing is attributable to communication or skill transfer rather than permission to take neutral steps.

#### A shared convention can resolve collective uncertainty

Remove the corner anchor from a 4-by-4 plain-weave grid. Both checkerboard phases satisfy every adjacency constraint. Under the uniform distribution over those two global solutions, each individual crossing has a perfectly calibrated marginal of 0.5. Independently sampling all sixteen crossings from their exact marginals yields a valid weave with probability only `2 / 2^16 = 1 / 32768`. If one crossing is revealed first and the other predictions are conditioned on it, the solution is uniquely determined. Exhaustive enumeration of the 65,536 binary grids confirms these counts.

Divide the weave into left and right halves. Each agent independently chooses one of the two locally valid phases and weaves its half correctly. Enumerating the four combinations shows that half of these pairs have four violations along the seam. A single shared phase bit resolves the ambiguity and makes all pairs consistent. This is an example where individually correct behavior can produce a collective failure.

This suggests a small experiment on the connection between masked diffusion and peer nudges. Compare one-shot independent unmasking, iterative conditional unmasking, and conditional unmasking with a shared coarse phase latent. In the multiagent setting, compare autonomous phase selection, exchange of proposed boundary crossings, and a one-bit negotiated convention. Report joint validity, communication cost, and retained uncertainty. The exact conditional sampler in this example is an oracle for calibration, not evidence about learned diffusion model quality.

Now generalize the environment to multiple strips, regions, anchors, and incompatible partial constraints. An agent needs to infer which uncertainties can be resolved locally and which depend on a partner's commitment. A useful learned skill is to identify the smallest piece of information that makes a joint completion possible. This becomes a concrete test of whether agents learn to give and request helpful nudges, rather than simply sharing their entire local state.

## Architectural extension: recurrent byte-level diffusion

[BLT](https://arxiv.org/abs/2412.09871) learns latent representations over adaptive byte patches. [BLT-D](https://arxiv.org/abs/2605.08044) adds a masked diffusion decoder over blocks of bytes while retaining a causal latent model. [CLA-1](https://constructoragi.com/cla-1) provides a complementary direction with persistent online parameter updates and a recurrent state hierarchy.

A candidate architecture would learn byte-level representations, carry them forward using a recurrent latent network, and generate bounded blocks through conditional masked diffusion. Advance the recurrent state on accepted blocks. Apply online parameter updates from observed outcomes and verified experience as above. A bounded decoder can use local bidirectional attention within the current block. A further hypothesis is to run diffusion at multiple abstraction levels so coarse predictions guide fine byte generation.

[The Efficiency Gap in Byte Modeling](https://arxiv.org/abs/2605.12928) demonstrates how independent masking harms learning over raw bytes. Its naive span masking ablation also performs poorly. A hierarchical decoder must address the joint reconstruction problem, and any learned patching mechanism must avoid using hidden clean bytes to select boundaries at generation time. Test compute and actual latency against a matched recurrent autoregressive baseline.

## References

- [Simple and Effective Masked Diffusion Language Models](https://arxiv.org/abs/2406.07524) — native objective and sampling for masked discrete diffusion.
- [Continual Diffusion with C-LoRA](https://arxiv.org/abs/2304.06027) — sequential low-rank adaptation in image diffusion.
- [Continual Learning of Diffusion Models with Generative Distillation](https://proceedings.mlr.press/v274/masip25a.html) — preserving reverse-process behavior across image-generation tasks.
- [d1: Scaling Reasoning in Diffusion Large Language Models via Reinforcement Learning](https://arxiv.org/abs/2504.12216) — masked supervised fine-tuning and diffusion-compatible reinforcement learning.
- [Stabilizing Language Models under Continual Learning via Condition-Anchored Distillation](https://arxiv.org/abs/2610.06940) — retention of denoising behavior in sequential language-model adaptation.
- [DiffusionGrow](https://openreview.net/pdf?id=pvqJiLXmUn) — proposed architectural growth for masked language-model adaptation.
- [Loss of Plasticity in Deep Continual Learning](https://www.nature.com/articles/s41586-024-07711-7) — sustained learning capacity over extended training streams.
- [FedWeIT](https://arxiv.org/abs/2003.03196) — selective transfer of parameters between continual learners.
