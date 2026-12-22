"""Verifiable continual-learning, multi-agent cross-play, and scratchpad metrics."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass
class ContinualEvalReport:
    """Structured evaluation scorecard for one agent configuration on a curriculum."""

    agent_name: str
    curriculum_name: str
    architecture_tag: str
    era_ids: list[str]
    zero_shot_scores: list[float]
    eval_matrix: list[list[float]]  # R[i][j]: score on era j after training era i
    cross_play_scores: list[float]  # Cross-play score on era i after training era i
    train_curves: dict[str, list[float]] = field(default_factory=dict)
    consolidation_steps_total: int = 0
    storage_summary: dict[str, float] = field(default_factory=dict)
    summary: dict[str, float] = field(default_factory=dict)
    gate_decisions: list[dict[str, Any]] = field(default_factory=list)
    num_agents: int | None = None

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "agent_name": self.agent_name,
            "curriculum_name": self.curriculum_name,
            "architecture_tag": self.architecture_tag,
            "era_ids": self.era_ids,
            "zero_shot_scores": [round(x, 6) for x in self.zero_shot_scores],
            "eval_matrix": [[round(x, 6) for x in row] for row in self.eval_matrix],
            "cross_play_scores": [round(x, 6) for x in self.cross_play_scores],
            "train_curves": {
                k: [round(x, 6) for x in v] for k, v in self.train_curves.items()
            },
            "consolidation_steps_total": self.consolidation_steps_total,
            "storage_summary": {k: round(v, 6) for k, v in self.storage_summary.items()},
            "summary": {k: round(v, 6) for k, v in self.summary.items()},
        }
        if self.num_agents is not None:
            out["num_agents"] = self.num_agents
        if self.gate_decisions:
            out["gate_decisions"] = self.gate_decisions
        return out


def compute_continual_summary(
    zero_shot: list[float],
    eval_matrix: list[list[float]],
    cross_play: list[float],
    storage_summary: dict[str, float],
) -> dict[str, float]:
    """Compute standard continual-learning + multi-agent hillclimb metrics.

    Metrics:
    - final_avg_score: mean over all eras j of R[E-1][j]
    - peak_current_avg: mean over eras i of R[i][i] (plasticity)
    - backward_transfer (BWT): mean_{j < E-1} (R[E-1][j] - R[j][j]); negative = forgetting
    - forward_transfer (FWT): mean_{j > 0} (R[j-1][j] - zero_shot[j])
    - cross_play_avg: mean held-out partner score across eras
    - cross_play_gap: max(0, peak_current_avg - cross_play_avg) (overfitting / collusion signal)
    - storage_hygiene: 1 - rejected_write_rate (penalizes unmanaged scratchpad overflow)
    - hillclimb_score: single scalar objective combining final_avg, cross_play, retention, hygiene
    """
    n_eras = len(eval_matrix)
    if n_eras == 0:
        return {"hillclimb_score": 0.0}

    final_row = eval_matrix[-1]
    final_avg = sum(final_row) / n_eras
    peak_diag = [eval_matrix[i][i] for i in range(n_eras)]
    peak_avg = sum(peak_diag) / n_eras

    if n_eras > 1:
        bwt = sum(final_row[j] - eval_matrix[j][j] for j in range(n_eras - 1)) / (n_eras - 1)
        fwt = sum(eval_matrix[j - 1][j] - zero_shot[j] for j in range(1, n_eras)) / (n_eras - 1)
    else:
        bwt = 0.0
        fwt = 0.0

    cross_play_avg = sum(cross_play) / len(cross_play) if cross_play else final_avg
    cross_play_gap = max(0.0, peak_avg - cross_play_avg)

    retention = max(0.0, min(1.0, 1.0 + bwt))
    total_writes = storage_summary.get("total_writes", 0.0)
    rejected = storage_summary.get("total_rejected_writes", 0.0)
    hygiene = 1.0 - (rejected / max(1.0, total_writes + rejected))

    # Composite hillclimb score rewards:
    # - strong end-of-curriculum average across ALL eras (plasticity + stability)
    # - strong held-out cross-play performance (resists self-play collusion)
    # - retention (low forgetting)
    # - clean bounded scratchpad management
    hillclimb_score = (
        0.45 * final_avg
        + 0.35 * cross_play_avg
        + 0.15 * retention
        + 0.05 * hygiene
    )

    return {
        "hillclimb_score": round(hillclimb_score, 6),
        "final_avg_score": round(final_avg, 6),
        "peak_current_avg": round(peak_avg, 6),
        "backward_transfer": round(bwt, 6),
        "forward_transfer": round(fwt, 6),
        "cross_play_avg": round(cross_play_avg, 6),
        "cross_play_gap": round(cross_play_gap, 6),
        "retention": round(retention, 6),
        "storage_hygiene": round(hygiene, 6),
    }


def format_markdown_table(reports: list[ContinualEvalReport]) -> str:
    """Render a concise Markdown leaderboard comparing evaluated agents."""
    header = (
        "| Agent | Arch | Hillclimb | Final Avg | Cross-Play | BWT (Forget) | FWT | Hygiene | Peak Bytes |\n"
        "|---|---|---:|---:|---:|---:|---:|---:|---:|"
    )
    rows = [header]
    for r in sorted(reports, key=lambda x: x.summary.get("hillclimb_score", 0.0), reverse=True):
        s = r.summary
        st = r.storage_summary
        rows.append(
            f"| {r.agent_name} | `{r.architecture_tag}` | "
            f"**{s.get('hillclimb_score', 0.0):.3f}** | "
            f"{s.get('final_avg_score', 0.0):.3f} | "
            f"{s.get('cross_play_avg', 0.0):.3f} | "
            f"{s.get('backward_transfer', 0.0):+.3f} | "
            f"{s.get('forward_transfer', 0.0):+.3f} | "
            f"{s.get('storage_hygiene', 0.0):.3f} | "
            f"{int(st.get('peak_private_bytes', 0) + st.get('peak_shared_bytes', 0))} |"
        )
    return "\n".join(rows)
