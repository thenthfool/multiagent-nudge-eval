# Shared Dock

**Shared Dock** is a three-agent scheduling eval. Two dispatchers have private job lists. A dock operator knows which slots are open. At the start of round two, the operator learns that one slot closed. The team must agree on a schedule and then commit independently.

## Run and replay

From the repository root, use Python 3.11 or newer. The scripted demo has no dependencies or credentials. An installed `continuum-eval` package provides the `flock-flow` command.

```sh
PYTHONPATH=src python3 -m flock_flow run --out run.json
PYTHONPATH=src python3 -m flock_flow replay run.json --seed 0 --protocol discussion
PYTHONPATH=src python3 -m flock_flow run --episodes 24 --out comparison.json
```

Seed `0` is the walkthrough. The greedy policy ships 10 points by claiming 10 a.m. for depot A. The exact solution ships 19 points by giving 10 a.m. to B and 11 a.m. to A. Seeds `0` through `23` are the first comparison suite. Each additional seed generates two sets of jobs with shared slot demand and a closure that lowers the achievable total.

The replay shows private observations, the closure, each round's messages, all three commitments, and the exact solution. The JSON preserves per-turn actions and model output usage when available. With `--out`, the runner saves each completed seed atomically, including both protocols when selected.

## Freeze and verify a suite

The checked-in [24-seed suite](../tests/fixtures/shared_dock_v1.json) contains the starting worlds for the first comparison. `freeze` creates other suites by saving the jobs, slots, and closures along with the seed IDs. A SHA-256 fingerprint identifies the exact suite contents.

```sh
mkdir -p runs/shared-dock
PYTHONPATH=src python3 -m flock_flow freeze --seed 24 --episodes 12 \
  --out runs/shared-dock/development-suite.json
PYTHONPATH=src python3 -m flock_flow run --suite tests/fixtures/shared_dock_v1.json \
  --out runs/shared-dock/greedy-v2.json
PYTHONPATH=src python3 -m flock_flow rescore runs/shared-dock/greedy-v2.json
```

Every new run embeds its frozen suite, including runs that start from `--seed`. The manifest stores the game rules and turn instructions and fingerprints them along with the suite, verifier version, backend identifier, and run settings. `rescore` rebuilds each round from the saved starting world and actions. It checks what each role saw, recomputes the score and summary, and reports the number of verified episodes. It needs no model or API key. Earlier run files still open with `replay`.

To resume, repeat the run command with `--resume` and the original `--out` path. The runner verifies saved seed groups and checks that the supplied settings match the original manifest. It starts at the first unfinished seed. With both protocols selected, an interrupted pair is rerun together. If the original suite file is unavailable, omit `--suite` to use the embedded copy.

Keep frozen worlds and full traces on the evaluator side during held-out runs. They contain private job lists and the closure. For external adapters, record the exact adapter and model revisions with the run. The manifest identifies the command by its fingerprint, and the user pins the code and model files that command loads.

## Protocols and score

| Protocol | First round | Second round | Third round |
|---|---|---|---|
| `discussion` | All roles broadcast | Dock observes closure, then all roles broadcast | All roles broadcast |
| `handoff` | Dispatchers each report their jobs | Dock observes closure and broadcasts a schedule | |

Agents receive messages at the end of each round. They submit final actions simultaneously. Dispatchers each choose job-to-slot assignments for their own depot and the dock operator chooses slot-to-depot reservations. Each job consumes one eligible open slot and requires a matching reservation. Unscheduled jobs and unused reservations are allowed.

Each episode earns `100 × shipped priority points / optimal priority points`. The oracle uses exact maximum-weight matching in the post-closure state. Invalid commitments, duplicate jobs or slots, and reservation mismatches void the plan. A malformed message is recorded as a silent turn. The run reports the mean score, valid-plan rate, and optimal-plan rate for each protocol on the same seeds.

## Run models

With `OPENAI_API_KEY` set, replace `MODEL_ID` with a model that supports JSON mode on the Responses API. This smoke run uses 18 model turns and compares both protocols on seed zero. [Responses API reference](https://developers.openai.com/api/reference/resources/responses/methods/create)

```sh
PYTHONPATH=src python3 -m flock_flow run --model MODEL_ID --out model-run.json
```

Each role receives the same total output-token allowance in either protocol. Discussion gets three messages of `--message-tokens` each. Handoff gets one message at triple that cap. Both use the same `--commit-tokens` per role. Context length and input-token usage can differ. The default scripted policy uses the same greedy plan in both protocols and is intended for offline smoke runs.

### Paired 24-seed eval

Run both protocols on seeds 0–23. Fix one model ID across all seats and both protocols. With the caps below, each team has 4,608 output tokens per episode in either protocol. The full model run uses 432 calls.

```sh
mkdir -p runs/shared-dock
PYTHONPATH=src python3 -m flock_flow run --protocol both --suite tests/fixtures/shared_dock_v1.json \
  --message-tokens 384 --commit-tokens 384 --out runs/shared-dock/greedy-v2.json
PYTHONPATH=src python3 -m flock_flow run --protocol both --suite tests/fixtures/shared_dock_v1.json \
  --message-tokens 384 --commit-tokens 384 --model MODEL_ID --out runs/shared-dock/model.json
```

Report the mean of the per-seed discussion-minus-handoff scores, along with each protocol’s valid-plan and optimal-plan rates. Keep the run JSON for inspecting individual seeds. The scripted control should average 94.60/100 in each protocol, with 100% valid plans and 66.7% optimal plans. Seed 0 should show 10 shipped points against an optimum of 19.

### Other agent backends

To use another model backend or your own policy, pass `--agent-command 'python3 path/to/agent.py'`. The runner starts the command once per turn and sends one JSON object on stdin.

| Request field | Meaning |
|---|---|
| `role` | `A`, `B`, or `dock` |
| `phase`, `round`, `protocol` | Message or commitment, round number, and protocol |
| `observation` | Private job list for a dispatcher or current slots for the dock |
| `messages` | Broadcasts from completed rounds, with `round`, `sender`, and `message` fields |
| `rules`, `instructions` | Game rules and action format for this turn |
| `max_output_tokens` | Generation cap for this turn |

Return exactly one JSON object on stdout. The adapter is responsible for enforcing the generation cap and reporting the backend's actual output-token count. For a deterministic policy using no model, return zero.

```json
{"action":{"message":"A1 can use 10:00 or 11:00 and is worth 10."},"output_tokens":24}
```

Dispatcher commitments use `{"assignments":[{"job":"A1","slot":"11:00"}]}` as the action. Dock commitments use `{"reservations":[{"slot":"11:00","depot":"A"}]}`. Use empty arrays to commit nothing.

## Continual learning and training gym

```sh
PYTHONPATH=src python3 examples/llm_continual_loop.py --task shared-dock
```

The example runs discussion followed by handoff through `ContinualHarness` and `LLMAgentAdapter`. The toy dock starts with the greedy policy and switches to exact matching after consolidation sees a suboptimal training trajectory. The matching policy schedules from jobs disclosed in messages. The example prints held-out scores before and after consolidation for each protocol. Running the example without `--task` runs Commons.

Use `GymConfig(env_name="shared_dock")` for sampled training episodes or create a `RegimeSpec` with `env_name="shared_dock"` and a `protocol` in `env_params` to select a protocol. In the harness and gym, `agent_0` operates the dock and `agent_1` and `agent_2` dispatch for A and B. Empty `available_actions` means a seat should return an empty action without a model call. For a messaging turn, put `{"message":"your message"}` in `AgentTurn.message`. For a commitment, put the assignments or reservations in `AgentTurn.action`. Shared Dock uses broadcasts for communication and gives every seat a terminal reward on the harness's 0–1 scale.

When running a dock policy against the scripted dispatchers, broadcast a JSON string containing a `plan` array. Each row gives the `job`, `depot`, and `slot`. The dispatchers commit from the latest readable plan after the closure, or leave their jobs unscheduled if they receive no readable plan.
