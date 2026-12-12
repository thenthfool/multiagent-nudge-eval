"""Provider-agnostic LLM & RL policy adapter with scratchpad tools and continual hooks."""

from __future__ import annotations

import json
from typing import Any, Callable

from continuum_eval.agent import Agent
from continuum_eval.storage import PersistentStore
from continuum_eval.types import (
    AgentCapabilities,
    AgentTurn,
    ConsolidationBudget,
    ConsolidationReport,
    EpisodeTrajectory,
    MemoryOp,
    Observation,
)

CompleteFn = Callable[[list[dict[str, str]], list[dict[str, Any]]], dict[str, Any]]
ConsolidateFn = Callable[[list[EpisodeTrajectory], ConsolidationBudget], ConsolidationReport]


def scratchpad_tool_schemas() -> list[dict[str, Any]]:
    """JSON-Schema tool definitions for LLM / RL tool-calling agents."""
    return [
        {
            "name": "env_action",
            "description": "Submit the environment action for this step (must match available_actions).",
            "parameters": {
                "type": "object",
                "properties": {
                    "action": {"type": "object"},
                    "message": {"type": ["object", "null"]},
                },
                "required": ["action"],
            },
        },
        {
            "name": "memory_op",
            "description": "Read/write/pin/delete entries in private scratchpad or shared persistent board.",
            "parameters": {
                "type": "object",
                "properties": {
                    "target": {"type": "string", "enum": ["private", "shared"]},
                    "op": {"type": "string", "enum": ["write", "append", "delete", "pin", "unpin"]},
                    "key": {"type": "string"},
                    "value": {"type": "string"},
                    "pinned": {"type": ["boolean", "null"]},
                    "source_refs": {"type": "array", "items": {"type": "string"}},
                },
                "required": ["target", "op", "key"],
            },
        },
    ]


class LLMAgentAdapter(Agent):
    """Wraps any LLM completion backend + optional continual-learning trainer (LoRA/RLVR).

    Expected `complete_fn(messages, tools)` return format:
        {
            "action": {...},              # required environment action dict
            "memory_ops": [               # optional list of MemoryOp dicts
                {"target": "private", "op": "write", "key": "...", "value": "...", "pinned": False}
            ],
            "message": {...} | None,      # optional ephemeral message to teammates
            "metadata": {...}             # optional diagnostics (token counts, logprobs, etc.)
        }
    """

    def __init__(
        self,
        name: str,
        complete_fn: CompleteFn,
        *,
        consolidate_fn: ConsolidateFn | None = None,
        system_prompt: str | None = None,
        max_context_turns: int = 12,
        uses_scratchpad: bool = True,
        uses_shared_store: bool = True,
    ) -> None:
        uses_cl = consolidate_fn is not None
        if uses_cl:
            tag = "llm_scratchpad_continual" if uses_scratchpad else "llm_continual"
        else:
            tag = "llm_scratchpad" if uses_scratchpad else "llm_stateless"
        super().__init__(
            name=name,
            capabilities=AgentCapabilities(
                uses_scratchpad=uses_scratchpad,
                uses_shared_store=uses_shared_store,
                uses_continual_learning=uses_cl,
                architecture_tag=tag,
            ),
        )
        self._complete_fn = complete_fn
        self._consolidate_fn = consolidate_fn
        self._system_prompt = system_prompt or (
            "You are a multi-agent policy evaluated in continuum-eval. "
            "Your ephemeral conversation context will be wiped at shift handoffs; "
            "use bounded private_scratchpad and shared_store memory_ops to persist critical facts."
        )
        self._max_context_turns = max_context_turns
        self._history: list[dict[str, str]] = []

    def reset_episode(self, agent_id: str, episode_meta: dict[str, Any]) -> None:
        _ = (agent_id, episode_meta)
        self._history = []

    def on_context_reset(self, reason: str, step: int) -> None:
        # Strict ephemeral wipe on shift handoff / compaction!
        _ = (reason, step)
        self._history = []

    def act(
        self,
        obs: Observation,
        private_store: PersistentStore,
        shared_store: PersistentStore,
    ) -> AgentTurn:
        _ = (private_store, shared_store)
        user_payload = {
            "agent_id": obs.agent_id,
            "env_name": obs.env_name,
            "era_id": obs.era_id,
            "step": obs.step,
            "max_steps": obs.max_steps,
            "shift_index": obs.shift_index,
            "just_reset_context": obs.just_reset_context,
            "public_state": obs.public_state,
            "private_state": obs.private_state,
            "available_actions": obs.available_actions,
            "messages": obs.messages,
            "private_scratchpad": obs.private_scratchpad,
            "shared_store": obs.shared_store,
        }
        messages = [
            {"role": "system", "content": self._system_prompt},
            *self._history[-self._max_context_turns * 2 :],
            {"role": "user", "content": json.dumps(user_payload, sort_keys=True)},
        ]
        response = self._complete_fn(messages, scratchpad_tool_schemas())
        action = response.get("action", {})
        raw_ops = response.get("memory_ops", [])
        mem_ops = []
        for op in raw_ops:
            refs = op.get("source_refs", [])
            if not isinstance(refs, list) or any(not isinstance(ref, str) or not ref for ref in refs):
                continue
            mem_ops.append(MemoryOp(
                target=op["target"],
                op=op["op"],
                key=op["key"],
                value=str(op.get("value", "")),
                pinned=op.get("pinned"),
                source_refs=tuple(refs),
            ))
        self._history.append({"role": "user", "content": messages[-1]["content"]})
        self._history.append({"role": "assistant", "content": json.dumps(response, sort_keys=True)})
        return AgentTurn(
            action=action,
            memory_ops=mem_ops,
            message=response.get("message"),
            metadata=dict(response.get("metadata", {})),
        )

    def consolidate(
        self,
        recent_trajectories: list[EpisodeTrajectory],
        budget: ConsolidationBudget,
    ) -> ConsolidationReport:
        if self.frozen or self._consolidate_fn is None:
            return ConsolidationReport()
        return self._consolidate_fn(recent_trajectories, budget)

    def clone_frozen(self) -> LLMAgentAdapter:
        """Return a frozen view sharing the same inference backend without mutating live weights."""
        cloned = LLMAgentAdapter(
            name=self.name,
            complete_fn=self._complete_fn,
            consolidate_fn=None,
            system_prompt=self._system_prompt,
            max_context_turns=self._max_context_turns,
            uses_scratchpad=self.capabilities.uses_scratchpad,
            uses_shared_store=self.capabilities.uses_shared_store,
        )
        cloned.frozen = True
        return cloned
