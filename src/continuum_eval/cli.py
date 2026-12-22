"""Command-line interface for running continuum-eval suites, local model discovery, and benchmarks."""

from __future__ import annotations

import argparse
import json
from dataclasses import replace
from pathlib import Path
from typing import Callable

from continuum_eval.agent import Agent
from continuum_eval.agents import LocalModelAgent, ModularBaselineAgent, PolicyTelemetry, RandomAgent
from continuum_eval.backends import (
    MODEL_PRESETS,
    MLXLocalBackend,
    MLXLoRAConsolidator,
    create_backend,
    discover_cached_hf_models,
    discover_local_servers,
)
from continuum_eval.env import player_count, seat_ids
from continuum_eval.envs import default_curricula, with_player_count
from continuum_eval.harness import ContinualHarness, HarnessConfig
from continuum_eval.metrics import ContinualEvalReport, format_markdown_table
from continuum_eval.types import ConsolidationBudget, RegimeSpec, StorageBudget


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


def _scale_regimes_fast(
    regimes: list[RegimeSpec],
    *,
    max_eras: int | None,
    train_episodes: int | None,
    eval_episodes: int | None,
    max_steps: int | None,
) -> list[RegimeSpec]:
    sliced = regimes[:max_eras] if max_eras is not None else list(regimes)
    out: list[RegimeSpec] = []
    for r in sliced:
        params = dict(r.env_params)
        if max_steps is not None:
            params["max_steps"] = max_steps
            if "reset_interval" in params:
                params["reset_interval"] = max(2, min(int(params["reset_interval"]), max_steps // 2))
            if "num_tickets" in params:
                params["num_tickets"] = max(2, min(int(params["num_tickets"]), max_steps // 3))
        out.append(
            replace(
                r,
                env_params=params,
                train_episodes=train_episodes if train_episodes is not None else r.train_episodes,
                eval_episodes=eval_episodes if eval_episodes is not None else r.eval_episodes,
            )
        )
    return out


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="continuum-eval",
        description="Hillclimbable multi-agent eval for continual learning & persistent scratchpad agents.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    # 1. Baseline suite
    run_p = sub.add_parser("run", help="Run a multi-era continual evaluation suite on reference baselines.")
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
        help="Persistence scope for private scratchpad (default: episode).",
    )
    run_p.add_argument(
        "--shared-scope",
        choices=["none", "episode", "era", "lifetime"],
        default="episode",
        help="Persistence scope for shared workspace store (default: episode).",
    )
    run_p.add_argument("--seed", type=int, default=42, help="Base deterministic seed.")
    run_p.add_argument("--json-out", type=str, default=None, help="Optional JSON report path.")
    run_p.add_argument("--export-rlvr", type=str, default=None, help="Optional RLVR JSONL export prefix.")

    # 2. Local model discovery
    models_p = sub.add_parser("models", help="List built-in local model presets, cached HF/MLX models, and live servers.")
    models_p.add_argument("--probe-servers", action="store_true", help="Probe localhost ports (8080, 11434, 1234, 8000).")

    # 3. Local model benchmark
    bench_p = sub.add_parser("bench-local", help="Benchmark one or more local models (MLX, Ollama, llama.cpp, Inkling).")
    bench_p.add_argument(
        "--models",
        nargs="+",
        required=True,
        help="Preset names (e.g. qwen2.5-1.5b-mlx, inkling-2-mini-server) or HF/Ollama model IDs.",
    )
    bench_p.add_argument(
        "--backend",
        choices=["mlx", "openai_compat", "transformers"],
        default=None,
        help="Force a backend (overrides preset default).",
    )
    bench_p.add_argument("--base-url", type=str, default=None, help="OpenAI-compatible server base URL.")
    bench_p.add_argument("--api-key", type=str, default="local", help="API key for OpenAI-compatible server.")
    bench_p.add_argument(
        "--curriculum",
        choices=["all", *sorted(default_curricula().keys())],
        default="commons_continual",
        help="Curriculum to benchmark (default: commons_continual).",
    )
    bench_p.add_argument("--no-scratchpad", action="store_true", help="Disable scratchpad tool usage (stateless ablation).")
    bench_p.add_argument("--continual-lora", action="store_true", help="Enable MLX LoRA continual consolidation between eras.")
    bench_p.add_argument("--lora-iters", type=int, default=4, help="Max LoRA update steps per consolidation.")
    bench_p.add_argument("--private-scope", choices=["none", "episode", "era", "lifetime"], default="episode")
    bench_p.add_argument("--shared-scope", choices=["none", "episode", "era", "lifetime"], default="episode")
    bench_p.add_argument("--max-tokens", type=int, default=192, help="Max completion tokens per step.")
    bench_p.add_argument("--temperature", type=float, default=0.0, help="Sampling temperature.")
    bench_p.add_argument("--enable-thinking", action="store_true", help="Enable model thinking mode if supported.")
    bench_p.add_argument("--max-eras", type=int, default=None, help="Limit number of eras (for quick local sweeps).")
    bench_p.add_argument("--train-episodes", type=int, default=None, help="Override train episodes per era.")
    bench_p.add_argument("--eval-episodes", type=int, default=None, help="Override eval episodes per era.")
    bench_p.add_argument("--max-steps", type=int, default=None, help="Override max steps per episode.")
    bench_p.add_argument("--seed", type=int, default=42)
    bench_p.add_argument("--json-out", type=str, default=None)

    # 4. Training Gym
    gym_p = sub.add_parser(
        "gym-train",
        help="Train a policy in MultiAgentTrainingGym (CPU CEM hillclimber or local MLX GRPO/RFT).",
    )
    gym_p.add_argument(
        "--mode",
        choices=["cpu-cem", "mlx-rft"],
        default="cpu-cem",
        help="Trainer mode: fast CPU evolutionary hillclimber or local MLX GRPO/RFT.",
    )
    gym_p.add_argument("--env", choices=["commons_ledger", "guild_relay"], default="commons_ledger")
    gym_p.add_argument("--model", type=str, default="qwen2.5-1.5b-mlx", help="Local MLX model for mlx-rft mode.")
    gym_p.add_argument("--rounds", type=int, default=6, help="Number of training rounds.")
    gym_p.add_argument("--group-size", type=int, default=4, help="GRPO rollouts per group (mlx-rft).")
    gym_p.add_argument("--num-groups", type=int, default=2, help="GRPO groups per round (mlx-rft).")
    gym_p.add_argument("--max-steps", type=int, default=8, help="Max steps per training episode (mlx-rft).")
    gym_p.add_argument("--lora-iters", type=int, default=4, help="MLX LoRA iterations per round.")
    gym_p.add_argument("--export-only", action="store_true", help="Collect GRPO JSONL rollouts without running LoRA.")
    gym_p.add_argument("--work-dir", type=str, default="runs/gym_train", help="Output directory for artifacts.")
    gym_p.add_argument("--seed", type=int, default=42)
    gym_p.add_argument("--json-out", type=str, default=None)
    for command in (run_p, bench_p, gym_p):
        command.add_argument(
            "--players", type=int,
            help="Simultaneous players per game, including the focal seat (Commons 2+, Guild 3+).",
        )
    return parser


def _cmd_models(probe_servers: bool) -> int:
    print("=== Built-in Local Model Presets ===")
    print("| Preset | Backend | Model ID | Notes |")
    print("|---|---|---|---|")
    for p in MODEL_PRESETS.values():
        print(f"| `{p.preset_id}` | `{p.backend}` | `{p.model_id}` | {p.notes} |")

    cached = discover_cached_hf_models()
    print(f"\n=== Locally Cached HuggingFace / MLX Models ({len(cached)}) ===")
    if not cached:
        print("None found in ~/.cache/huggingface/hub")
    else:
        for item in cached:
            print(f"- `{item['model_id']}` (backend: `{item['recommended_backend']}`)")

    if probe_servers:
        print("\n=== Local OpenAI-Compatible Server Probes ===")
        for srv in discover_local_servers():
            status = f"ONLINE models={srv['models']}" if srv["reachable"] else "offline"
            print(f"- {srv['label']} ({srv['base_url']}): {status}")
    return 0


def _selected_curricula(args: argparse.Namespace) -> dict[str, list[RegimeSpec]]:
    curricula = default_curricula()
    if args.curriculum == "all":
        if args.players is not None:
            raise SystemExit("--players requires a single --curriculum (each game has its own roster).")
        return curricula
    regimes = curricula[args.curriculum]
    if args.players is not None:
        try:
            regimes = with_player_count(regimes, args.players)
        except ValueError as exc:
            raise SystemExit(str(exc)) from exc
    return {args.curriculum: regimes}


def _cmd_bench_local(args: argparse.Namespace) -> int:
    use_scratchpad = not args.no_scratchpad
    all_output: dict[str, list[dict]] = {}

    for cname, raw_regimes in _selected_curricula(args).items():
        regimes = _scale_regimes_fast(
            raw_regimes,
            max_eras=args.max_eras,
            train_episodes=args.train_episodes,
            eval_episodes=args.eval_episodes,
            max_steps=args.max_steps,
        )
        print(f"\n=== Local Model Benchmark: {cname} ({len(seat_ids(raw_regimes[0]))} players, {len(regimes)} eras) ===")
        reports: list[ContinualEvalReport] = []
        telemetries: dict[str, PolicyTelemetry] = {}

        for mspec in args.models:
            print(f"[bench-local] loading {mspec}...", flush=True)
            backend = create_backend(
                mspec,
                backend=args.backend,
                base_url=args.base_url,
                api_key=args.api_key,
                enable_thinking=args.enable_thinking,
            )
            consolidator = None
            if args.continual_lora:
                if not isinstance(backend, MLXLocalBackend):
                    raise SystemExit("--continual-lora currently requires the `mlx` backend.")
                work_dir = Path("runs") / "lora" / mspec.replace("/", "_")
                consolidator = MLXLoRAConsolidator(backend=backend, work_dir=work_dir)

            tel = PolicyTelemetry()
            telemetries[mspec] = tel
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
                consolidation_budget=ConsolidationBudget(
                    max_update_steps=args.lora_iters,
                    max_replay_episodes=16,
                ),
                consolidate_every_n_episodes=0,  # Consolidate once per era for local LoRA speed
                base_seed=args.seed,
            )
            harness = ContinualHarness(cfg)
            rep = harness.evaluate_curriculum(
                curriculum_name=cname,
                regimes=regimes,
                agent_factory=lambda aid, b=backend, c=consolidator, t=tel, n=mspec: LocalModelAgent(
                    name=n,
                    backend=b,
                    use_scratchpad=use_scratchpad,
                    consolidate_fn=(c if aid == "agent_0" else None),
                    max_tokens=args.max_tokens,
                    temperature=args.temperature,
                    shared_telemetry=t,
                ),
                agent_label=mspec,
            )
            reports.append(rep)
            d = tel.to_dict()
            print(
                f"[bench-local] done {mspec}: hillclimb={rep.summary['hillclimb_score']:.3f} "
                f"parse={d['parse_success_rate']*100:.1f}% latency={d['avg_latency_s']:.2f}s "
                f"tok/s={d['tokens_per_second']:.1f}",
                flush=True,
            )
            backend.unload()

            if args.json_out:
                all_output[cname] = [
                    {**r.to_dict(), "policy_telemetry": telemetries[r.agent_name].to_dict()}
                    for r in reports
                ]
                out_path = Path(args.json_out)
                out_path.parent.mkdir(parents=True, exist_ok=True)
                out_path.write_text(json.dumps(all_output, indent=2), encoding="utf-8")

        print(format_markdown_table(reports))
        print("\n| Model | Calls | Parse OK | Avg Latency (s) | Tok/s |")
        print("|---|---:|---:|---:|---:|")
        for mspec, tel in telemetries.items():
            d = tel.to_dict()
            print(
                f"| `{mspec}` | {int(d['calls'])} | {d['parse_success_rate']*100:.1f}% | "
                f"{d['avg_latency_s']:.2f}s | {d['tokens_per_second']:.1f} |"
            )

        all_output[cname] = [
            {**r.to_dict(), "policy_telemetry": telemetries[r.agent_name].to_dict()}
            for r in reports
        ]

    if args.json_out:
        out_path = Path(args.json_out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(all_output, indent=2), encoding="utf-8")
        print(f"\nSaved JSON benchmark results to {out_path}")

    return 0


def _cmd_gym_train(args: argparse.Namespace) -> int:
    from continuum_eval.gym import EvolutionaryGymTrainer, LocalRFTGymTrainer

    if args.mode == "cpu-cem" and args.env != "commons_ledger":
        raise SystemExit("The CPU trainer uses Commons Ledger. Use --mode mlx-rft for Guild Relay.")
    try:
        players = player_count(args.env, args.players)
    except ValueError as exc:
        raise SystemExit(str(exc)) from exc
    print(f"{args.env} · {players} players")
    if args.mode == "cpu-cem":
        trainer = EvolutionaryGymTrainer(seed=args.seed, num_agents=players)
        policy, logs = trainer.train(rounds=args.rounds)
        print(f"\n=== MultiAgentTrainingGym CPU Hillclimb ({args.rounds} rounds, seed={args.seed}) ===")
        print("| Round | Train Mean | Held-Out Hillclimb | Held-Out Final Avg | Held-Out Cross-Play | Pool Snaps |")
        print("|---:|---:|---:|---:|---:|---:|")
        for lg in logs:
            print(
                f"| {lg.round_index} | {lg.train_mean_score:.3f} | **{lg.heldout_hillclimb_score:.3f}** | "
                f"{lg.heldout_final_avg:.3f} | {lg.heldout_cross_play:.3f} | {lg.partner_pool_snapshots} |"
            )
        print(f"\nLearned params: { {k: round(v, 3) for k, v in policy.params.items()} }")
        if args.json_out:
            out_path = Path(args.json_out)
            out_path.parent.mkdir(parents=True, exist_ok=True)
            out_path.write_text(
                json.dumps([lg.to_dict() for lg in logs], indent=2), encoding="utf-8"
            )
        return 0

    backend = create_backend(args.model, backend="mlx")
    assert isinstance(backend, MLXLocalBackend)
    rft = LocalRFTGymTrainer(
        backend=backend,
        env_name=args.env,
        num_agents=players,
        work_dir=args.work_dir,
        seed=args.seed,
    )
    round_summaries = []
    for r in range(1, args.rounds + 1):
        res = rft.run_round(
            round_index=r,
            num_groups=args.num_groups,
            group_size=args.group_size,
            max_steps=args.max_steps,
            lora_iters=args.lora_iters,
            train_lora=not args.export_only,
        )
        round_summaries.append(res)
        print(
            f"[gym-rft] round={r} mean_score={res['mean_group_score']:.3f} "
            f"winners={res['winners_selected']}/{res['exported_trajectories']} "
            f"lora_updated={res['lora_updated']} jsonl={res['jsonl_path']}",
            flush=True,
        )
    backend.unload()
    if args.json_out:
        out_path = Path(args.json_out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(round_summaries, indent=2), encoding="utf-8")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.command == "models":
        return _cmd_models(probe_servers=args.probe_servers)

    if args.command == "bench-local":
        return _cmd_bench_local(args)

    if args.command == "gym-train":
        return _cmd_gym_train(args)

    if args.command == "run":
        factories = _baseline_registry(args.seed)
        all_reports: dict[str, list[dict]] = {}

        for cname, regimes in _selected_curricula(args).items():
            print(f"\n=== Curriculum: {cname} ({len(seat_ids(regimes[0]))} players, {len(regimes)} eras) ===")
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
