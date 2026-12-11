"""Command-line runner and replay for Shared Dock."""

import argparse
import json
import math
import os
import shlex
import sys
import tempfile
from functools import partial
from pathlib import Path
from textwrap import indent
from typing import Any

from .agents import command_agent, openai_agent, scripted_agent
from .artifacts import EVAL, RUN_VERSION, fingerprint, freeze_suite, new_run, suite_scenarios, verify_run
from .game import generate_scenario
from .runner import DEFAULT_COMMIT_TOKENS, DEFAULT_MESSAGE_TOKENS, ROUNDS, AgentError, run_episode, summarize


def read_json(path: Path) -> Any:
    with path.open(encoding="utf-8") as handle:
        return json.load(handle)


def write_json(path: Path, value: dict[str, Any]) -> None:
    with tempfile.NamedTemporaryFile(dir=path.parent, mode="w", encoding="utf-8", delete=False) as handle:
        temporary_path = Path(handle.name)
        try:
            json.dump(value, handle, indent=2, ensure_ascii=False, allow_nan=False)
            handle.write("\n")
            handle.close()
            temporary_path.replace(path)
        finally:
            temporary_path.unlink(missing_ok=True)


def freeze_command(args: argparse.Namespace) -> None:
    suite = freeze_suite([generate_scenario(seed) for seed in range(args.seed, args.seed + args.episodes)])
    if args.out.exists() and read_json(args.out) != suite:
        raise ValueError("output already contains a different suite; use a new path")
    write_json(args.out, suite)
    print(f"Frozen {args.episodes} Shared Dock scenarios ({suite['sha256']})")
    print(f"Suite saved to {args.out.resolve()}")


def run_command(args: argparse.Namespace) -> None:
    protocols = list(ROUNDS) if args.protocol == "both" else [args.protocol]
    config = {
        "protocols": protocols,
        "message_tokens": args.message_tokens,
        "commit_tokens": args.commit_tokens,
    }
    agent = scripted_agent
    backend = "scripted-greedy"
    if args.model:
        api_key = os.environ.get("OPENAI_API_KEY")
        if not api_key:
            raise AgentError("set OPENAI_API_KEY to run an OpenAI model")
        agent = partial(openai_agent, model=args.model, api_key=api_key, timeout=args.timeout)
        backend = f"openai/{args.model}"
        config["timeout"] = args.timeout
    if args.agent_command:
        command = shlex.split(args.agent_command)
        if not command:
            raise AgentError("--agent-command requires an executable")
        agent = partial(command_agent, command=command, timeout=args.timeout)
        backend = "local-command"
        config["command_sha256"] = fingerprint(command)
        config["timeout"] = args.timeout

    prior = read_json(args.out) if args.resume else None
    if args.resume:
        verify_run(prior)
    if args.suite:
        suite = read_json(args.suite)
    elif args.resume:
        suite = prior["suite"]
    else:
        first_seed = args.seed if args.seed is not None else 0
        count = args.episodes if args.episodes is not None else 1
        suite = freeze_suite([generate_scenario(seed) for seed in range(first_seed, first_seed + count)])

    scenarios = suite_scenarios(suite)
    run = new_run(suite, backend, config)
    completed = 0
    checkpoint_saved = args.resume
    if args.resume:
        if args.seed is not None or args.episodes is not None:
            first_seed = args.seed if args.seed is not None else scenarios[0].seed
            count = args.episodes if args.episodes is not None else len(scenarios)
            if [scenario.seed for scenario in scenarios] != list(range(first_seed, first_seed + count)):
                raise ValueError("requested seeds differ from the saved run")
        if run["manifest_sha256"] != prior["manifest_sha256"]:
            raise ValueError("the suite, prompts, or run settings differ from the saved manifest")
        run = prior
        completed = len(run["episodes"]) // len(protocols)
    elif args.out and not args.out.exists():
        write_json(args.out, run)
        checkpoint_saved = True

    for scenario in scenarios[completed:]:
        try:
            batch = [run_episode(scenario, protocol, agent, args.message_tokens, args.commit_tokens) for protocol in protocols]
        except AgentError as error:
            completed = len(run["episodes"]) // len(protocols)
            checkpoint = f" Resume from {args.out.resolve()} with --resume." if checkpoint_saved else ""
            raise AgentError(f"seed {scenario.seed} failed after {completed} completed seeds. {error}.{checkpoint}") from error
        run["episodes"].extend(batch)
        run["summary"] = summarize(run["episodes"])
        if args.out:
            write_json(args.out, run)
            checkpoint_saved = True
        if backend != "scripted-greedy" and len(scenarios) > 1:
            finished = len(run["episodes"]) // len(protocols)
            print(f"Finished seed {scenario.seed} ({finished}/{len(scenarios)})", file=sys.stderr, flush=True)

    print(f"Shared Dock | {backend} | {len(scenarios)} seeds | suite {suite['sha256'][:12]}")
    for protocol, metrics in run["summary"].items():
        print(
            f"{protocol:10}  score {metrics['mean_score']:6.2f}/100"
            f"  |  valid {metrics['valid_plan_rate']:6.1%}  |  optimal {metrics['optimal_plan_rate']:6.1%}"
        )
    if len(protocols) == 2:
        delta = run["summary"]["discussion"]["mean_score"] - run["summary"]["handoff"]["mean_score"]
        print(f"Discussion minus handoff: {delta:+.2f} points")
    if args.out:
        print(f"Replay saved to {args.out.resolve()}")


def replay_command(args: argparse.Namespace) -> None:
    run = read_json(args.path)
    if not isinstance(run, dict) or run.get("version") not in (1, RUN_VERSION) or run.get("eval") != EVAL:
        raise ValueError("expected a supported Shared Dock replay")
    episode = next((
        episode for episode in run["episodes"]
        if (args.seed is None or episode["seed"] == args.seed)
        and (args.protocol is None or episode["protocol"] == args.protocol)
    ), None)
    if episode is None:
        raise ValueError("the run file has no episode matching the requested seed and protocol")

    print(f"Shared Dock | seed {episode['seed']} | {episode['protocol']} | {run['agent']}")
    print("\nPrivate observations on each role's first turn")
    seen_roles = set()
    for turn in episode["turns"]:
        role = turn["role"]
        if role in seen_roles:
            continue
        print(f"  {role} (round {turn['round']}): {json.dumps(turn['observation'], ensure_ascii=False)}")
        seen_roles.add(role)
        if len(seen_roles) == 3:
            break

    previous_round = 0
    for turn in episode["turns"]:
        if turn["round"] != previous_round:
            previous_round = turn["round"]
            if previous_round == episode["event"]["round"]:
                print(f"\nClosure at {episode['event']['closed_slot']} (observed privately by dock)")
            heading = "Simultaneous commitments" if turn["phase"] == "commit" else f"Round {previous_round}"
            print(f"\n{heading}")
        if turn["phase"] == "message":
            text = turn["action"]["message"] if turn["action"] else ""
            body = text or (f"[{turn['issue']}]" if turn["issue"] else "[silent]")
        else:
            body = turn["issue"] or json.dumps(turn["action"], ensure_ascii=False)
        print(f"  {turn['role']}")
        print(indent(body, "    "))

    result = episode["result"]
    print(f"\nScore {result['score']:.2f}/100 | Shipped {result['shipped_points']} of {result['optimal_points']} possible points")
    print(f"Oracle schedule {json.dumps(result['optimal_assignments'], ensure_ascii=False)}")
    for error in result["errors"]:
        print(f"  Invalid: {error}")
    if episode["output_tokens"] is not None:
        print(f"Output tokens {episode['output_tokens']} of {episode['output_token_budget']}")


def rescore_command(args: argparse.Namespace) -> None:
    report = verify_run(read_json(args.path))
    print(json.dumps(report, indent=2, ensure_ascii=False))


def main() -> None:
    parser = argparse.ArgumentParser(prog="flock-flow", description="Freeze, run, and verify Shared Dock evaluations.")
    commands = parser.add_subparsers(dest="command", required=True)
    freeze = commands.add_parser("freeze", help="write a versioned suite with complete initial worlds")
    freeze.add_argument("--seed", type=int, default=0, help="first seed (default 0)")
    freeze.add_argument("--episodes", type=int, default=24, help="number of consecutive seeds (default 24)")
    freeze.add_argument("--out", type=Path, required=True)
    freeze.set_defaults(handler=freeze_command)

    run = commands.add_parser("run", help="run a seeded eval")
    run.add_argument("--seed", type=int, help="first seed (default 0)")
    run.add_argument("--episodes", type=int, help="number of consecutive seeds (default 1)")
    run.add_argument("--suite", type=Path, help="use a frozen suite instead of generating scenarios")
    run.add_argument("--resume", action="store_true", help="continue the saved --out run under its original manifest")
    run.add_argument("--protocol", choices=(*ROUNDS, "both"), default="both")
    run.add_argument("--out", type=Path, help="save a JSON replay and scores to this path")
    agent = run.add_mutually_exclusive_group()
    agent.add_argument("--model", help="OpenAI model ID, using OPENAI_API_KEY")
    agent.add_argument("--agent-command", help="local executable and arguments for the JSON agent protocol")
    run.add_argument("--message-tokens", type=int, default=DEFAULT_MESSAGE_TOKENS, help="output cap per discussion message")
    run.add_argument("--commit-tokens", type=int, default=DEFAULT_COMMIT_TOKENS, help="output cap per commitment")
    run.add_argument("--timeout", type=float, default=90, help="seconds per external agent turn")
    run.set_defaults(handler=run_command)

    replay = commands.add_parser("replay", help="inspect a saved episode")
    replay.add_argument("path", type=Path)
    replay.add_argument("--seed", type=int)
    replay.add_argument("--protocol", choices=ROUNDS)
    replay.set_defaults(handler=replay_command)

    rescore = commands.add_parser("rescore", help="recompute and verify saved scores offline")
    rescore.add_argument("path", type=Path)
    rescore.set_defaults(handler=rescore_command)

    args = parser.parse_args()
    if args.command in ("run", "freeze"):
        if (args.seed is not None and args.seed < 0) or (args.episodes is not None and args.episodes < 1):
            commands.choices[args.command].error("--seed must be nonnegative and --episodes must be positive")
        if args.out and not args.out.parent.is_dir():
            commands.choices[args.command].error("the --out parent directory must exist")
    if args.command == "run":
        if args.suite and (args.seed is not None or args.episodes is not None):
            run.error("--suite supplies the seeds and episode count")
        if args.resume and not args.out:
            run.error("--resume requires --out")
        if args.out and args.suite and args.out.resolve() == args.suite.resolve():
            run.error("--out and --suite must name different files")
        if args.message_tokens < 16 or args.commit_tokens < 16:
            run.error("output token caps must be at least 16")
        if not math.isfinite(args.timeout) or args.timeout <= 0:
            run.error("--timeout must be a positive finite number")
    try:
        args.handler(args)
    except (AgentError, OSError, ValueError) as error:
        parser.exit(1, f"flock-flow: {error}\n")


if __name__ == "__main__":
    main()
