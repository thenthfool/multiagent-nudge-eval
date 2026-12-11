import io
import json
import sys
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from copy import deepcopy
from pathlib import Path
from unittest.mock import patch

from flock_flow import __main__ as cli
from flock_flow.agents import scripted_agent
from flock_flow.artifacts import freeze_suite, new_run, suite_scenarios, verify_run
from flock_flow.game import generate_scenario
from flock_flow.runner import AgentError, run_episode, summarize


class ArtifactTests(unittest.TestCase):
    def test_frozen_worlds_round_trip_and_detect_changes(self):
        scenarios = [generate_scenario(seed) for seed in range(3)]
        suite = json.loads(json.dumps(freeze_suite(scenarios)))
        self.assertEqual(suite_scenarios(suite), scenarios)
        suite["scenarios"][0]["jobs"][0]["points"] += 1
        with self.assertRaisesRegex(ValueError, "fingerprint"):
            suite_scenarios(suite)

    def test_offline_rescore_checks_world_actions_and_complete_seed_pairs(self):
        scenario = generate_scenario(0)
        protocols = ["discussion", "handoff"]
        run = new_run(freeze_suite([scenario]), "scripted-greedy", {
            "protocols": protocols, "message_tokens": 384, "commit_tokens": 384,
        })
        run["episodes"] = [run_episode(scenario, protocol, scripted_agent, 384, 384) for protocol in protocols]
        run["summary"] = summarize(run["episodes"])
        self.assertEqual(verify_run(run)["summary"], run["summary"])

        partial = deepcopy(run)
        partial["episodes"].pop()
        with self.assertRaisesRegex(ValueError, "complete seed groups"):
            verify_run(partial)

        altered = deepcopy(run)
        altered["episodes"][0]["turns"][0]["observation"]["jobs"][0]["points"] += 1
        with self.assertRaisesRegex(ValueError, "inconsistent recorded turn"):
            verify_run(altered)

        altered = deepcopy(run)
        altered["episodes"][0]["result"]["score"] = 100
        with self.assertRaisesRegex(ValueError, "does not match offline replay"):
            verify_run(altered)

        altered = deepcopy(run)
        altered["summary"]["discussion"]["mean_score"] = 100
        with self.assertRaisesRegex(ValueError, "summary does not match"):
            verify_run(altered)

    def test_resume_uses_saved_worlds_and_only_runs_unfinished_seed_groups(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "run.json"
            args = ["flock-flow", "run", "--episodes", "3", "--out", str(path)]

            def interrupted(scenario, protocol, *rest):
                if scenario.seed == 1 and protocol == "handoff":
                    raise AgentError("simulated backend interruption")
                return run_episode(scenario, protocol, *rest)

            with patch.object(sys, "argv", args), patch.object(cli, "run_episode", side_effect=interrupted):
                with redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                    cli.main()
            checkpoint = path.read_bytes()
            self.assertEqual(verify_run(json.loads(checkpoint))["verified_episodes"], 2)

            with patch.object(sys, "argv", [*args, "--resume", "--message-tokens", "512"]):
                with patch.object(cli, "run_episode", side_effect=AssertionError("unexpected model run")):
                    with redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                        cli.main()
            self.assertEqual(path.read_bytes(), checkpoint)

            with patch.object(sys, "argv", ["flock-flow", "run", "--resume", "--out", str(path)]):
                with patch.object(cli, "generate_scenario", side_effect=AssertionError("unexpected regeneration")):
                    with patch.object(cli, "run_episode", wraps=run_episode) as execute, redirect_stdout(io.StringIO()):
                        cli.main()
            self.assertEqual([call.args[0].seed for call in execute.call_args_list], [1, 1, 2, 2])
            resumed = json.loads(path.read_bytes())
            self.assertEqual(resumed["episodes"][:2], json.loads(checkpoint)["episodes"])
            self.assertEqual(verify_run(resumed)["verified_episodes"], 6)

            fresh = Path(directory) / "fresh.json"
            with patch.object(sys, "argv", [*args[:-1], str(fresh)]), redirect_stdout(io.StringIO()):
                cli.main()
            self.assertEqual(path.read_bytes(), fresh.read_bytes())
