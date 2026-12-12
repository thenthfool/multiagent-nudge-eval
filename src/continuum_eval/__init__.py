"""continuum-eval: Hillclimbable multi-agent eval for continual learning & persistent storage."""

from continuum_eval.agent import Agent
from continuum_eval.checkpoints import CheckpointLedger, PolicyRef, hash_artifact_dir
from continuum_eval.controlled_experiment import (
    ArmResult,
    ControlledExperimentReport,
    run_controlled_2x2,
)
from continuum_eval.env import MultiAgentEnv
from continuum_eval.envs import ENV_REGISTRY, default_curricula, make_env
from continuum_eval.experiment_plan import (
    ExperimentArm,
    ExperimentManifest,
    ResolvedRunPlan,
    default_2x2_arms,
    resolve_local_model_revision,
    resolve_run_plan,
)
from continuum_eval.gating import (
    ConsolidationGate,
    GateConfig,
    GateDecision,
    PromotionCoordinator,
    PromotionOutcome,
)
from continuum_eval.harness import ContinualHarness, HarnessConfig
from continuum_eval.metrics import ContinualEvalReport, compute_continual_summary, format_markdown_table
from continuum_eval.seeds import DEFAULT_SEED_POLICY, SeedBand, SeedPolicy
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
    "ArchiveEvent",
    "ArmResult",
    "CheckpointLedger",
    "ConsolidationBudget",
    "ConsolidationGate",
    "ConsolidationReport",
    "ContinualEvalReport",
    "ContinualHarness",
    "ControlledExperimentReport",
    "DEFAULT_SEED_POLICY",
    "ENV_REGISTRY",
    "EpisodeTrajectory",
    "ExperimentArm",
    "ExperimentManifest",
    "GateConfig",
    "GateDecision",
    "HarnessConfig",
    "MemoryEntry",
    "MemoryOp",
    "MultiAgentEnv",
    "Observation",
    "PersistentStore",
    "PolicyRef",
    "PromotionCoordinator",
    "PromotionOutcome",
    "RegimeSpec",
    "ResolvedRunPlan",
    "SeedBand",
    "SeedPolicy",
    "StepTransition",
    "StorageBudget",
    "StorageTelemetry",
    "compute_continual_summary",
    "default_2x2_arms",
    "default_curricula",
    "format_markdown_table",
    "hash_artifact_dir",
    "make_env",
    "resolve_local_model_revision",
    "resolve_run_plan",
    "run_controlled_2x2",
]
