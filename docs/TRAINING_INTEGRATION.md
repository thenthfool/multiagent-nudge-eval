# Training Integration Guide (RLVR, Continual LoRA, and Tool-Calling Agents)

## 1. Plugging in an LLM / Policy Endpoint

Use `LLMAgentAdapter` from `continuum_eval.agents`:

```python
from continuum_eval import ContinualHarness, HarnessConfig, default_curricula
from continuum_eval.agents import LLMAgentAdapter

def complete_fn(messages, tools):
    # Call vLLM / Tinker / MLX / OpenAI / Anthropic / Gemini
    # Return {"action": {...}, "memory_ops": [...], "message": None}
    ...

def consolidate_fn(trajectories, budget):
    # Run bounded GRPO / PPO / LoRA SFT + replay on verifiable trajectory rewards
    ...

harness = ContinualHarness(HarnessConfig(export_rlvr_path="runs/train.jsonl"))
report = harness.evaluate_curriculum(
    "guild_continual",
    default_curricula()["guild_continual"],
    agent_factory=lambda aid: LLMAgentAdapter(
        name="my_policy_v1",
        complete_fn=complete_fn,
        consolidate_fn=consolidate_fn,
    ),
)
```

## 2. RLVR / GRPO Rollout Pattern

For synchronous or asynchronous RLVR training (e.g., GRPO over groups of $G$ rollouts per seed):

1. Sample a training `RegimeSpec` and a batch of training seeds (`seed_offset + k`).
2. Run $G$ rollouts per seed via `harness.run_episode(..., split="train", learn=False)`.
3. Use `metrics["primary_score"]` (or per-step dense rewards `transition.reward`) as the verifiable group-relative advantage signal.
4. Keep `eval_episodes` on disjoint `seed_offset + 50_000` (retention/IID) and `seed_offset + 90_000` (cross-play) strictly out of the RL buffer.
5. Periodically run `harness.evaluate_curriculum(...)` to track `hillclimb_score`, `cross_play_gap`, and `backward_transfer` across checkpoints.

## 3. Continual Learning & Replay Best Practices

- Keep a fixed-size **episodic replay reservoir** stratified by `era_id` (or inferred regime signature) inside `consolidate()`.
- Enforce `budget.max_update_steps` and `budget.max_replay_episodes` so comparisons between continual algorithms (e.g., replay vs. EWC vs. LoRA merging vs. scratchpad distillation) are compute-matched.
- Override `clone_frozen()` if your agent holds non-deepcopyable GPU tensors or remote adapter IDs: return a lightweight wrapper pinned to the current checkpoint/adapter ID with `frozen = True`.
