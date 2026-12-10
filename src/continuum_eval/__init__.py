"""continuum-eval: Hillclimbable multi-agent eval for continual learning & persistent storage."""

from continuum_eval.agent import Agent
from continuum_eval.env import MultiAgentEnv
from continuum_eval.envs import ENV_REGISTRY, default_curricula, make_env
from continuum_eval.gating import ConsolidationGate, GateConfig, GateDecision
from continuum_eval.harness import ContinualHarness, HarnessConfig
from continuum_eval.metrics import ContinualEvalReport, compute_continual_summary, format_markdown_table
from continuum_eval.storage import PersistentStore
from continuum_eval.types import (
    AgentCapabilities,
    AgentTurn,
    ArchiveEvent,
    ConsolidationBudget,
    ConsolidationReport,
    EpisodeTrajectory,
    MemoryEntry,
    MemoryOp,
    Observation,
    RegimeSpec,
    StepTransition,
    StorageBudget,
    StorageTelemetry,
)

__all__ = [
    "Agent",
    "AgentCapabilities",
    "AgentTurn",
    "ConsolidationBudget",
    "ConsolidationReport",
    "ContinualEvalReport",
    "ContinualHarness",
    "ENV_REGISTRY",
    "EpisodeTrajectory",
    "HarnessConfig",
    "MemoryEntry",
    "MemoryOp",
    "MultiAgentEnv",
    "Observation",
    "PersistentStore",
    "RegimeSpec",
    "StepTransition",
    "StorageBudget",
    "StorageTelemetry",
    "compute_continual_summary",
    "default_curricula",
    "format_markdown_table",
    "make_env",
]
