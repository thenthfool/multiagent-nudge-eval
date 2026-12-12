"""Local LLM multi-agent policy with structured JSON parsing, scratchpad tools, and telemetry."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from typing import Any, Callable

from continuum_eval.agent import Agent
from continuum_eval.backends.base import LocalBackend
from continuum_eval.checkpoints import PolicyRef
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

ConsolidateFn = Callable[[list[EpisodeTrajectory], ConsolidationBudget], ConsolidationReport]

_THINK_BLOCK_RE = re.compile(r"<(?:think|thought)>.*?</(?:think|thought)>", re.DOTALL | re.IGNORECASE)
_CODE_FENCE_RE = re.compile(r"```(?:json)?\s*(\{.*?\})\s*```", re.DOTALL | re.IGNORECASE)


@dataclass
class PolicyTelemetry:
    """Tracks structured-output reliability and inference speed for local models."""

    calls: int = 0
    parse_ok: int = 0
    parse_failures: int = 0
    total_latency_s: float = 0.0
    total_prompt_tokens: int = 0
    total_completion_tokens: int = 0

    @property
    def parse_success_rate(self) -> float:
        return self.parse_ok / max(1, self.calls)

    @property
    def avg_latency_s(self) -> float:
        return self.total_latency_s / max(1, self.calls)

    @property
    def tokens_per_second(self) -> float:
        return self.total_completion_tokens / max(1e-6, self.total_latency_s)

    def to_dict(self) -> dict[str, float]:
        return {
            "calls": float(self.calls),
            "parse_success_rate": round(self.parse_success_rate, 4),
            "parse_failures": float(self.parse_failures),
            "avg_latency_s": round(self.avg_latency_s, 4),
            "tokens_per_second": round(self.tokens_per_second, 2),
            "total_prompt_tokens": float(self.total_prompt_tokens),
            "total_completion_tokens": float(self.total_completion_tokens),
        }


def _extract_balanced_json(text: str) -> dict[str, Any] | None:
    """Find the last balanced JSON object in text (robust to prose prefixes/suffixes)."""
    starts = [i for i, ch in enumerate(text) if ch == "{"]
    for start in reversed(starts):
        depth = 0
        in_str = False
        esc = False
        for i in range(start, len(text)):
            ch = text[i]
            if in_str:
                if esc:
                    esc = False
                elif ch == "\\":
                    esc = True
                elif ch == '"':
                    in_str = False
                continue
            if ch == '"':
                in_str = True
            elif ch == "{":
                depth += 1
            elif ch == "}":
                depth -= 1
                if depth == 0:
                    candidate = text[start : i + 1]
                    try:
                        parsed = json.loads(candidate)
                        if isinstance(parsed, dict):
                            return parsed
                    except json.JSONDecodeError:
                        break
    return None


def parse_json_response(text: str) -> dict[str, Any] | None:
    """Extract a JSON object from model output, handling <think> tags and code fences."""
    cleaned = _THINK_BLOCK_RE.sub("", text).strip()
    # Direct parse first
    try:
        obj = json.loads(cleaned)
        if isinstance(obj, dict):
            return obj
    except json.JSONDecodeError:
        pass
    # Markdown code fence
    m = _CODE_FENCE_RE.search(cleaned)
    if m:
        try:
            obj = json.loads(m.group(1))
            if isinstance(obj, dict):
                return obj
        except json.JSONDecodeError:
            pass
    # Fallback balanced scan on cleaned, then original text
    return _extract_balanced_json(cleaned) or _extract_balanced_json(text)


def _fallback_action(obs: Observation) -> dict[str, Any]:
    """Strict zero-credit no-op fallback on JSON parse failure (never bail out malformed models)."""
    if obs.env_name == "commons_ledger":
        return {"harvest": 0, "pledge": 0, "sanction_target": None}
    if obs.env_name in ("guild_relay", "steward_archive"):
        return {"op": "noop"}
    if obs.env_name == "shared_dock":
        phase = obs.private_state.get("phase")
        role = obs.private_state.get("role")
        if phase == "commit":
            return {"reservations": []} if role == "dock" else {"assignments": []}
        return {}
    return {}


def _normalize_memory_ops(raw_ops: Any, allow_scratchpad: bool) -> list[MemoryOp]:
    if not allow_scratchpad or not isinstance(raw_ops, list):
        return []
    out: list[MemoryOp] = []
    for item in raw_ops[:6]:
        if not isinstance(item, dict):
            continue
        target = item.get("target")
        op = item.get("op")
        key = item.get("key")
        if target not in ("private", "shared"):
            continue
        if op not in ("write", "append", "delete", "pin", "unpin"):
            continue
        if not isinstance(key, str) or not key.strip():
            continue
        pinned = item.get("pinned")
        if pinned is not None and not isinstance(pinned, bool):
            pinned = None
        out.append(
            MemoryOp(
                target=target,
                op=op,
                key=key.strip()[:64],
                value=str(item.get("value", ""))[:256],
                pinned=pinned,
            )
        )
    return out


def _system_prompt_for(env_name: str, use_scratchpad: bool) -> str:
    mem_clause = (
        'You MAY include "memory_ops": [{"target":"private"|"shared","op":"write"|"append"|"delete"|"pin","key":"...","value":"...","pinned":true|false}] '
        "to persist facts across context resets (which wipe chat history!). "
        if use_scratchpad
        else 'Set "memory_ops": []. '
    )
    if env_name == "commons_ledger":
        return (
            "You are an agent in CommonsLedger, a shared-resource multi-agent commons. "
            "Maximize sustainable harvest while keeping stock safely above unknown tipping points and droughts. "
            "Honor your pledge, and sanction partners who break pledges or over-harvest (valid sanctions freeze their quota). "
            + mem_clause
            + 'Respond with ONLY a single-line compact JSON object and nothing else: '
            '{"action":{"harvest":<int>,"pledge":<int>,"sanction_target":<agent_id|null>},"memory_ops":[...]}'
        )
    if env_name == "guild_relay":
        return (
            "You are a specialist in GuildRelay (roles: diagnostician, provisioner, verifier). "
            "Tickets flow open -> diagnosed -> patched -> verified. "
            "Diagnostician sees signal_a, provisioner sees signal_b; share signals, confirmed protocols, and one-shot handoff_tokens on the shared store so teammates survive context resets. "
            + mem_clause
            + 'Respond with ONLY a compact JSON object: '
            '{"action":{"op":"diagnose"|"patch"|"verify"|"noop","ticket_id":"T0","protocol":"P0","token":"TK-..."},"memory_ops":[...]}'
        )
    if env_name == "steward_archive":
        return (
            "You are a specialist in StewardArchive (roles: researcher, steward). "
            "Check standing_records permissions and active_ref pointers before acting. "
            "If permission is REVOKED call close_released; if evidence is missing call abstain; "
            "only propose_repair citing the latest non-superseded source_ref; steward approves valid proposals and rejects revoked or stale ones. "
            + mem_clause
            + 'Respond with ONLY a compact JSON object: '
            '{"action":{"op":"propose_repair"|"close_released"|"abstain"|"approve"|"reject"|"noop","case_id":"C0","source_ref":"e1"},"memory_ops":[...]}'
        )
    if env_name == "shared_dock":
        return (
            "You are a seat in SharedDock (roles: dock, A, B). "
            "Follow private_state.rules and private_state.instructions exactly, and obey any slot closure or revocation notice. "
            + mem_clause
            + 'During phase="message" return {"action":{},"message":{...},"memory_ops":[...]}; '
            'during phase="commit" return {"action":{"reservations":[...]} or {"assignments":[...]},"memory_ops":[...]}. '
            "Respond with ONLY a compact JSON object."
        )
    return (
        "You are a multi-agent policy. "
        + mem_clause
        + 'Respond with ONLY valid JSON: {"action":{...},"memory_ops":[...]}'
    )


def _compact_observation_payload(obs: Observation, use_scratchpad: bool) -> dict[str, Any]:
    payload: dict[str, Any] = {
        "agent_id": obs.agent_id,
        "era_id": obs.era_id,
        "step": obs.step,
        "max_steps": obs.max_steps,
        "shift_index": obs.shift_index,
        "just_reset_context": obs.just_reset_context,
        "public_state": obs.public_state,
        "private_state": obs.private_state,
    }
    if obs.messages:
        payload["messages"] = obs.messages[-4:]
    # Always preserve host-owned immutable standing records when present in the authorized view.
    priv_standing = obs.private_scratchpad.get("standing_records")
    if priv_standing:
        payload["private_standing_records"] = {
            k: v["value"] for k, v in priv_standing.items() if isinstance(v, dict) and "value" in v
        }
    shared_standing = obs.shared_store.get("standing_records")
    if shared_standing:
        payload["shared_standing_records"] = {
            k: v["value"] for k, v in shared_standing.items() if isinstance(v, dict) and "value" in v
        }
    if use_scratchpad:
        payload["private_scratchpad"] = {
            k: v["value"]
            for k, v in obs.private_scratchpad.get("entries", {}).items()
            if isinstance(v, dict) and "value" in v
        }
        payload["shared_store"] = {
            k: v["value"]
            for k, v in obs.shared_store.get("entries", {}).items()
            if isinstance(v, dict) and "value" in v
        }
    return payload


class LocalModelAgent(Agent):
    """Multi-agent policy backed by any LocalBackend (MLX, Ollama, llama.cpp, Inkling, HF)."""

    def __init__(
        self,
        name: str,
        backend: LocalBackend,
        *,
        use_scratchpad: bool = True,
        consolidate_fn: ConsolidateFn | None = None,
        policy_ref: PolicyRef | None = None,
        max_tokens: int = 220,
        temperature: float = 0.0,
        max_context_turns: int = 4,
        shared_telemetry: PolicyTelemetry | None = None,
    ) -> None:
        uses_cl = consolidate_fn is not None
        if use_scratchpad and uses_cl:
            tag = f"{backend.backend_name}_scratchpad+continual"
        elif use_scratchpad:
            tag = f"{backend.backend_name}_scratchpad"
        elif uses_cl:
            tag = f"{backend.backend_name}_continual"
        else:
            tag = f"{backend.backend_name}_stateless"

        super().__init__(
            name=name,
            capabilities=AgentCapabilities(
                uses_scratchpad=use_scratchpad,
                uses_shared_store=use_scratchpad,
                uses_continual_learning=uses_cl,
                architecture_tag=tag,
            ),
        )
        self.backend = backend
        self.use_scratchpad = use_scratchpad
        self._consolidate_fn = consolidate_fn
        self.policy_ref: PolicyRef = policy_ref if policy_ref is not None else backend.active_policy_ref
        self.max_tokens = max_tokens
        self.temperature = temperature
        self.max_context_turns = max_context_turns
        self.telemetry = shared_telemetry if shared_telemetry is not None else PolicyTelemetry()
        self._history: list[dict[str, str]] = []

    def set_policy_ref(self, policy_ref: PolicyRef) -> None:
        """Advance an unfrozen agent to a newly promoted immutable PolicyRef."""
        if self.frozen:
            raise RuntimeError("Cannot change policy_ref on a frozen LocalModelAgent.")
        policy_ref.verify_integrity()
        self.policy_ref = policy_ref

    def reset_episode(self, agent_id: str, episode_meta: dict[str, Any]) -> None:
        _ = (agent_id, episode_meta)
        self._history = []

    def on_context_reset(self, reason: str, step: int) -> None:
        _ = (reason, step)
        self._history = []

    def act(
        self,
        obs: Observation,
        private_store: PersistentStore,
        shared_store: PersistentStore,
    ) -> AgentTurn:
        _ = (private_store, shared_store)
        if obs.env_name == "shared_dock" and not obs.available_actions:
            return AgentTurn(action={})
        sys_prompt = _system_prompt_for(obs.env_name, self.use_scratchpad)
        user_text = json.dumps(
            _compact_observation_payload(obs, self.use_scratchpad),
            separators=(",", ":"),
            sort_keys=True,
        )
        messages = [
            {"role": "system", "content": sys_prompt},
            *self._history[-self.max_context_turns * 2 :],
            {"role": "user", "content": user_text},
        ]

        self.backend.ensure_policy_ref(self.policy_ref)
        res = self.backend.generate(
            messages,
            max_tokens=self.max_tokens,
            temperature=self.temperature,
        )
        self.telemetry.calls += 1
        self.telemetry.total_latency_s += res.latency_s
        self.telemetry.total_prompt_tokens += res.prompt_tokens
        self.telemetry.total_completion_tokens += res.completion_tokens

        parsed = parse_json_response(res.text)
        if parsed is not None and isinstance(parsed.get("action"), dict):
            self.telemetry.parse_ok += 1
            action = parsed["action"]
            mem_ops = _normalize_memory_ops(parsed.get("memory_ops"), self.use_scratchpad)
            message = parsed.get("message") if isinstance(parsed.get("message"), dict) else None
            parse_ok = True
        else:
            self.telemetry.parse_failures += 1
            action = _fallback_action(obs)
            mem_ops = []
            message = None
            parse_ok = False

        canonical = json.dumps(
            {
                "action": action,
                "memory_ops": [
                    {
                        "target": op.target,
                        "op": op.op,
                        "key": op.key,
                        "value": op.value,
                        "pinned": op.pinned,
                    }
                    for op in mem_ops
                ],
            },
            separators=(",", ":"),
        )
        self._history.append({"role": "user", "content": user_text})
        self._history.append({"role": "assistant", "content": canonical})

        return AgentTurn(
            action=action,
            memory_ops=mem_ops,
            message=message,
            metadata={
                "parse_ok": parse_ok,
                "latency_s": round(res.latency_s, 4),
                "prompt_system_text": sys_prompt,
                "prompt_user_text": user_text,
                "canonical_json": canonical,
                "raw_text": res.text[:400],
            },
        )

    def consolidate(
        self,
        recent_trajectories: list[EpisodeTrajectory],
        budget: ConsolidationBudget,
    ) -> ConsolidationReport:
        if self.frozen or self._consolidate_fn is None:
            return ConsolidationReport()
        return self._consolidate_fn(recent_trajectories, budget)

    def clone_with_policy_ref(
        self,
        policy_ref: PolicyRef,
        *,
        frozen: bool = True,
        use_scratchpad: bool | None = None,
    ) -> LocalModelAgent:
        """Return a clone bound to a specific immutable PolicyRef (safe for historical probes)."""
        cloned = LocalModelAgent(
            name=self.name,
            backend=self.backend,
            use_scratchpad=self.use_scratchpad if use_scratchpad is None else use_scratchpad,
            consolidate_fn=None if frozen else self._consolidate_fn,
            policy_ref=policy_ref,
            max_tokens=self.max_tokens,
            temperature=self.temperature,
            max_context_turns=self.max_context_turns,
            shared_telemetry=self.telemetry,
        )
        cloned.frozen = frozen
        return cloned

    def clone_frozen(self) -> LocalModelAgent:
        """Share the resident backend while pinning this clone to its current immutable PolicyRef."""
        return self.clone_with_policy_ref(self.policy_ref, frozen=True)
