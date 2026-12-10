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
from .game import generate_scenario
from .runner import DEFAULT_COMMIT_TOKENS, DEFAULT_MESSAGE_TOKENS, ROUNDS, AgentError, run_episode, summarize


def write_run(path: Path, run: dict[str, Any]) -> None:
    with tempfile.NamedTemporaryFile(dir=path.parent, mode="w", encoding="utf-8", delete=False) as handle:
        temporary_path = Path(handle.name)
        try:
            json.dump(run, handle, indent=2, ensure_ascii=False)
            handle.write("\n")
            handle.close()
            temporary_path.replace(path)
        finally:
            temporary_path.unlink(missing_ok=True)


def run_command(args: argparse.Namespace) -> None:
    protocols = tuple(ROUNDS) if args.protocol == "both" else (args.protocol,)
    agent = scripted_agent
    backend = "scripted-greedy"
    if args.model:
        api_key = os.environ.get("OPENAI_API_KEY")
        if not api_key:
            raise AgentError("set OPENAI_API_KEY to run an OpenAI model")
        agent = partial(openai_agent, model=args.model, api_key=api_key, timeout=args.timeout)
        backend = f"openai/{args.model}"
    if args.agent_command:
        command = shlex.split(args.agent_command)
        if not command:
            raise AgentError("--agent-command requires an executable")
        agent = partial(command_agent, command=command, timeout=args.timeout)
        backend = "local-command"

    run = {
        "version": 1,
        "eval": "shared-dock",
        "agent": backend,
        "config": {
            "seed_start": args.seed,
            "requested_episodes_per_protocol": args.episodes,
            "protocols": list(protocols),
            "message_tokens": args.message_tokens,
            "commit_tokens": args.commit_tokens,
        },
        "episodes": [],
        "summary": {},
    }
    for seed in range(args.seed, args.seed + args.episodes):
        scenario = generate_scenario(seed)
        try:
            batch = [run_episode(scenario, protocol, agent, args.message_tokens, args.commit_tokens) for protocol in protocols]
        except AgentError as error:
            completed = len(run["episodes"]) // len(protocols)
            checkpoint = f" See {args.out.resolve()} for completed seeds." if completed and args.out else ""
            raise AgentError(f"seed {seed} failed after {completed} completed seeds. {error}.{checkpoint}") from error
        run["episodes"].extend(batch)
        run["summary"] = summarize(run["episodes"])
        if args.out:
            write_run(args.out, run)
        if backend != "scripted-greedy" and args.episodes > 1:
            print(f"Finished seed {seed} ({seed - args.seed + 1}/{args.episodes})", file=sys.stderr, flush=True)

    print(f"Shared Dock | {backend} | seeds {args.seed}–{args.seed + args.episodes - 1}")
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
    with args.path.open(encoding="utf-8") as handle:
        run = json.load(handle)
    if not isinstance(run, dict) or run.get("version") != 1 or run.get("eval") != "shared-dock":
        raise ValueError("expected a Shared Dock version 1 run file")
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


def main() -> None:
    parser = argparse.ArgumentParser(prog="flock-flow", description="Run or replay the Shared Dock multiagent eval.")
    commands = parser.add_subparsers(dest="command", required=True)
    run = commands.add_parser("run", help="run a seeded eval")
    run.add_argument("--seed", type=int, default=0, help="first seed (default 0)")
    run.add_argument("--episodes", type=int, default=1, help="number of consecutive seeds (default 1)")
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

    args = parser.parse_args()
    if args.command == "run":
        if args.seed < 0 or args.episodes < 1:
            run.error("--seed must be nonnegative and --episodes must be positive")
        if args.message_tokens < 16 or args.commit_tokens < 16:
            run.error("output token caps must be at least 16")
        if not math.isfinite(args.timeout) or args.timeout <= 0:
            run.error("--timeout must be a positive finite number")
        if args.out and not args.out.parent.is_dir():
            run.error("the --out parent directory must exist")
    try:
        args.handler(args)
    except (AgentError, OSError, ValueError) as error:
        parser.exit(1, f"flock-flow: {error}\n")


if __name__ == "__main__":
    main()
