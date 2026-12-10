import io
import itertools
import json
import sys
import unittest
from copy import deepcopy
from unittest.mock import patch

from continuum_eval import ContinualHarness, HarnessConfig, PersistentStore, RegimeSpec, make_env
from continuum_eval.gym import GymConfig, MultiAgentTrainingGym
from continuum_eval.types import AgentTurn
from flock_flow.agents import command_agent, openai_agent, scripted_agent
from flock_flow.game import generate_scenario, optimal_schedule, score_submissions
from flock_flow.runner import AgentError, Reply, run_episode


class ScoringTests(unittest.TestCase):
    def setUp(self):
        self.scenario = generate_scenario(0)
        self.actions = {
            "A": {"assignments": [{"job": "A1", "slot": "11:00"}]},
            "B": {"assignments": [{"job": "B1", "slot": "10:00"}]},
            "dock": {"reservations": [{"slot": "11:00", "depot": "A"}, {"slot": "10:00", "depot": "B"}]},
        }

    def test_greedy_and_optimal_results(self):
        optimal = score_submissions(self.scenario, self.actions)
        greedy = run_episode(self.scenario, "discussion", scripted_agent, 128, 128)["result"]
        self.assertEqual((optimal["score"], optimal["shipped_points"]), (100, 19))
        self.assertTrue(greedy["valid"])
        self.assertAlmostEqual(greedy["score"], 100 * 10 / 19)

    def test_invalid_commitments_void_the_plan(self):
        cases = [
            ("A", {"assignments": [{"job": "B1", "slot": "11:00"}]}, "unowned job"),
            ("A", {"assignments": [{"job": "A1", "slot": "09:00"}]}, "unavailable slot"),
            ("A", {"assignments": [{"job": "A1", "slot": "10:00"}]}, "assigned more than once"),
            ("A", {"assignments": [{"job": "A1", "slot": "11:00"}] * 2}, "A1 was assigned more"),
            ("A", {"assignments": {"A1": "11:00"}}, "malformed assignments"),
            ("B", {"assignments": [{"job": "B1", "slot": "11:00"}]}, "ineligible for"),
            ("dock", {"reservations": [{"slot": "11:00", "depot": "B"}]}, "lacks a reservation"),
            ("dock", {"reservations": [{"slot": "11:00", "depot": "A"}] * 2}, "reserved 11:00 more"),
        ]
        for role, action, error in cases:
            with self.subTest(role=role, action=action):
                result = score_submissions(self.scenario, {**self.actions, role: action})
                self.assertFalse(result["valid"])
                self.assertEqual(result["score"], 0)
                self.assertTrue(any(error in detail for detail in result["errors"]))

    def test_exact_oracle_against_exhaustive_slot_choices(self):
        for seed in range(24):
            with self.subTest(seed=seed):
                scenario = generate_scenario(seed)
                self.assertEqual(scenario, generate_scenario(seed))
                choices = [
                    [None, *(job for job in scenario.jobs if slot in job.eligible_slots)]
                    for slot in scenario.open_slots
                ]
                expected = 0
                for schedule in itertools.product(*choices):
                    selected = [job for job in schedule if job is not None]
                    if len(set(selected)) == len(selected):
                        expected = max(expected, sum(job.points for job in selected))
                optimal, plan = optimal_schedule(scenario.jobs, scenario.open_slots)
                self.assertEqual(optimal, expected)
                dock_reservations = []
                actions = {"A": {"assignments": []}, "B": {"assignments": []}, "dock": {"reservations": dock_reservations}}
                for job in scenario.jobs:
                    if job.id in plan:
                        actions[job.depot]["assignments"].append({"job": job.id, "slot": plan[job.id]})
                        dock_reservations.append({"slot": plan[job.id], "depot": job.depot})
                self.assertEqual(score_submissions(scenario, actions)["score"], 100)


class RunnerTests(unittest.TestCase):
    def test_role_visibility_and_round_barriers(self):
        turns = {}

        def agent(turn):
            turns[turn["round"], turn["role"]] = deepcopy(turn)
            return scripted_agent(turn)

        run_episode(generate_scenario(0), "discussion", agent, 128, 128)
        self.assertEqual(turns[1, "B"]["messages"], [])
        self.assertEqual([job["id"] for job in turns[1, "B"]["observation"]["jobs"]], ["B1"])
        self.assertEqual(turns[1, "dock"]["observation"], {"open_slots": ["09:00", "10:00", "11:00"], "closed_slot": None})
        self.assertEqual(turns[2, "dock"]["observation"], {"open_slots": ["10:00", "11:00"], "closed_slot": "09:00"})
        self.assertNotIn("closed_slot", turns[2, "A"]["observation"])
        self.assertTrue(all(message["round"] == 1 for message in turns[2, "A"]["messages"]))
        self.assertEqual(turns[4, "A"]["messages"], turns[4, "dock"]["messages"])

    def test_per_role_budgets_match_and_count_actual_usage(self):
        def agent(turn):
            return Reply(scripted_agent(turn).action, 24)

        scenario = generate_scenario(0)
        discussion = run_episode(scenario, "discussion", agent, 100, 50)
        handoff = run_episode(scenario, "handoff", agent, 100, 50)
        for episode in (discussion, handoff):
            for role in ("A", "B", "dock"):
                self.assertEqual(sum(turn["max_output_tokens"] for turn in episode["turns"] if turn["role"] == role), 350)
            self.assertEqual(episode["output_token_budget"], 1050)
        self.assertEqual(discussion["output_tokens"], 12 * 24)
        self.assertEqual(handoff["output_tokens"], 6 * 24)

    def test_command_adapter_and_reported_budget(self):
        driver = "import json, sys; turn = json.load(sys.stdin); print(json.dumps({'action': {'message': turn['role']}, 'output_tokens': 2}))"
        reply = command_agent({"role": "A"}, command=[sys.executable, "-c", driver], timeout=5)
        self.assertEqual(reply, Reply({"message": "A"}, 2))
        with self.assertRaisesRegex(AgentError, "invalid output token usage"):
            run_episode(generate_scenario(0), "handoff", lambda turn: Reply({}, 1000), 100, 50)

    def test_openai_adapter_maps_the_role_view_and_usage(self):
        response = {
            "status": "completed",
            "usage": {"output_tokens": 8},
            "output": [
                {"type": "reasoning"},
                {"type": "message", "content": [{"type": "output_text", "text": '{"message":"hi"}'}]},
            ],
        }
        turn = {
            "role": "B", "phase": "message", "protocol": "handoff", "round": 1,
            "rules": "game rules", "instructions": "return JSON", "messages": [],
            "observation": generate_scenario(0).observe("B", False), "max_output_tokens": 300,
        }
        with patch("flock_flow.agents.urlopen", return_value=io.BytesIO(json.dumps(response).encode())) as send:
            reply = openai_agent(turn, model="test-model", api_key="test-key", timeout=10)
        request = json.loads(send.call_args.args[0].data)
        self.assertEqual(reply, Reply({"message": "hi"}, 8))
        self.assertEqual(request["max_output_tokens"], 300)
        self.assertFalse(request["store"])
        self.assertEqual(json.loads(request["input"])["observation"], turn["observation"])

    def test_scripted_partners_handle_unstructured_dock_messages(self):
        def agent(turn):
            if turn["role"] == "dock" and turn["phase"] == "message":
                return Reply({"message": "I have not chosen a schedule."})
            return scripted_agent(turn)

        result = run_episode(generate_scenario(0), "discussion", agent, 128, 128)["result"]
        self.assertTrue(result["valid"])
        self.assertEqual(result["shipped_points"], 0)


class ContinualIntegrationTests(unittest.TestCase):
    def test_native_harness_matches_standalone_scores_and_roles(self):
        harness = ContinualHarness(HarnessConfig())
        env = make_env("shared_dock")
        for protocol in ("discussion", "handoff"):
            with self.subTest(protocol=protocol):
                regime = RegimeSpec("dock", "shared_dock", "Test dock", {"protocol": protocol})
                agents = {aid: env.make_scripted_partner("cooperator", 0) for aid in env.agent_ids()}
                private = {aid: PersistentStore(aid, harness.config.private_budget) for aid in agents}
                shared = PersistentStore("shared", harness.config.shared_budget)
                trajectories, metrics = harness.run_episode(
                    regime, 0, 0, 0, "train", agents, private, shared, learn=False,
                )
                standalone = run_episode(generate_scenario(0), protocol, scripted_agent, 384, 384)
                self.assertEqual(metrics["primary_score"], standalone["result"]["score"] / 100)
                self.assertTrue(all(trajectory.total_reward == metrics["primary_score"] for trajectory in trajectories.values()))
                operator = trajectories["agent_0"]
                dock_round_one = operator.transitions[0].observation
                self.assertEqual(bool(dock_round_one.available_actions), protocol == "discussion")
                self.assertEqual(operator.transitions[1].observation.private_state["observation"]["closed_slot"], "09:00")
                self.assertEqual(len(operator.transitions), 4 if protocol == "discussion" else 3)

    def test_training_gym_can_sample_and_finish_a_shared_dock_episode(self):
        gym = MultiAgentTrainingGym(GymConfig(env_name="shared_dock"))
        dock = gym.env.make_scripted_partner("cooperator", 0)
        observations = gym.reset(seed=0, focal_agent=dock)
        observation = observations["agent_0"]
        terminated = truncated = False
        for _ in range(observation.max_steps):
            action = dock.act(observation, gym.private_stores["agent_0"], gym.shared_store)
            self.assertIsInstance(action, AgentTurn)
            observation, reward, terminated, truncated, info = gym.step_focal(action)
        self.assertTrue(terminated)
        self.assertFalse(truncated)
        self.assertAlmostEqual(reward, 10 / 19)
        self.assertEqual(info["episode_metrics"]["valid_plan"], 1.0)
