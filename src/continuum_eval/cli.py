"""Command-line interface for running continuum-eval suites and ablation ladders."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Callable

from continuum_eval.agent import Agent
from continuum_eval.agents import ModularBaselineAgent, RandomAgent
from continuum_eval.envs import default_curricula
from continuum_eval.harness import ContinualHarness, HarnessConfig
from continuum_eval.metrics import ContinualEvalReport, format_markdown_table
from continuum_eval.types import StorageBudget


def _baseline_registry(seed: int) -> dict[str, Callable[[str], Agent]]:
    return {
        "random": lambda aid: RandomAgent(name="random", seed=seed),
        "stateless": lambda aid: ModularBaselineAgent(
            name="stateless", use_scratchpad=False, use_continual=False, seed=seed
        ),
        "scratchpad": lambda aid: ModularBaselineAgent(
            name="scratchpad", use_scratchpad=True, use_continual=False, seed=seed
        ),
        "continual_noreplay": lambda aid: ModularBaselineAgent(
            name="continual_noreplay",
            use_scratchpad=False,
            use_continual=True,
            use_replay=False,
            seed=seed,
        ),
        "continual_replay": lambda aid: ModularBaselineAgent(
            name="continual_replay",
            use_scratchpad=False,
            use_continual=True,
            use_replay=True,
            seed=seed,
        ),
        "hybrid_noreplay": lambda aid: ModularBaselineAgent(
            name="hybrid_noreplay",
            use_scratchpad=True,
            use_continual=True,
            use_replay=False,
            seed=seed,
        ),
        "hybrid_replay": lambda aid: ModularBaselineAgent(
            name="hybrid_replay",
            use_scratchpad=True,
            use_continual=True,
            use_replay=True,
            seed=seed,
        ),
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="continuum-eval",
        description="Hillclimbable multi-agent eval for continual learning & persistent scratchpad agents.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    run_p = sub.add_parser("run", help="Run a multi-era continual evaluation suite.")
    run_p.add_argument(
        "--curriculum",
        choices=["all", *sorted(default_curricula().keys())],
        default="all",
        help="Curriculum to run (default: all).",
    )
    run_p.add_argument(
        "--agents",
        nargs="+",
        default=[
            "random",
            "stateless",
            "scratchpad",
            "continual_noreplay",
            "continual_replay",
            "hybrid_noreplay",
            "hybrid_replay",
        ],
        help="Baseline agents to evaluate.",
    )
    run_p.add_argument(
        "--private-scope",
        choices=["none", "episode", "era", "lifetime"],
        default="episode",
        help="Persistence scope for private scratchpad (default: episode — isolates in-episode scratchpad vs continual weights).",
    )
    run_p.add_argument(
        "--shared-scope",
        choices=["none", "episode", "era", "lifetime"],
        default="episode",
        help="Persistence scope for shared workspace store (default: episode).",
    )
    run_p.add_argument("--seed", type=int, default=42, help="Base deterministic seed.")
    run_p.add_argument("--json-out", type=str, default=None, help="Optional JSON report path.")
    run_p.add_argument("--export-rlvr", type=str, default=None, help="Optional RLVR JSONL trajectory export path.")
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.command == "run":
        curricula = default_curricula()
        selected = (
            list(curricula.items())
            if args.curriculum == "all"
            else [(args.curriculum, curricula[args.curriculum])]
        )
        factories = _baseline_registry(args.seed)
        all_reports: dict[str, list[dict]] = {}

        for cname, regimes in selected:
            print(f"\n=== Curriculum: {cname} ({len(regimes)} eras) ===")
            reports: list[ContinualEvalReport] = []
            for agent_key in args.agents:
                if agent_key not in factories:
                    raise SystemExit(
                        f"Unknown agent '{agent_key}'. Available: {sorted(factories)}"
                    )
                rlvr_path = (
                    f"{args.export_rlvr}.{cname}.{agent_key}.jsonl"
                    if args.export_rlvr
                    else None
                )
                cfg = HarnessConfig(
                    private_budget=StorageBudget(
                        max_bytes=2048,
                        max_entries=24,
                        max_pins=6,
                        eviction_policy="lru_unpinned",
                        persistence_scope=args.private_scope,
                    ),
                    shared_budget=StorageBudget(
                        max_bytes=3072,
                        max_entries=32,
                        max_pins=8,
                        eviction_policy="lru_unpinned",
                        persistence_scope=args.shared_scope,
                    ),
                    base_seed=args.seed,
                    export_rlvr_path=rlvr_path,
                )
                harness = ContinualHarness(cfg)
                rep = harness.evaluate_curriculum(
                    curriculum_name=cname,
                    regimes=regimes,
                    agent_factory=factories[agent_key],
                    agent_label=agent_key,
                )
                reports.append(rep)

            print(format_markdown_table(reports))
            all_reports[cname] = [r.to_dict() for r in reports]

        if args.json_out:
            out_path = Path(args.json_out)
            out_path.parent.mkdir(parents=True, exist_ok=True)
            out_path.write_text(json.dumps(all_reports, indent=2), encoding="utf-8")
            print(f"\nSaved JSON scorecard to {out_path}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
