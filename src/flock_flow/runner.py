"""Run isolated role turns and collect commitments."""

from dataclasses import dataclass
from statistics import mean
from typing import Any, Callable

from .game import DEPOTS, ROLES, Scenario, score_submissions


ROUNDS = {
    "discussion": (ROLES, ROLES, ROLES),
    "handoff": (DEPOTS, ("dock",)),
}
DEFAULT_MESSAGE_TOKENS = 384
DEFAULT_COMMIT_TOKENS = 384
RULES = (
    "You are one member of a Shared Dock team. Maximize your team's shipped priority points. "
    "A job uses one eligible open slot and needs a matching dock reservation for its depot. "
    "Each job and each slot can be assigned at most once. Leave any job unscheduled as needed. "
    "An invalid commitment anywhere voids the team plan. The dock alone observes one closure "
    "at the start of round 2. Messages are shared only at round boundaries. "
    "Commitments are simultaneous, and your submission cannot see the other commitments."
)


class AgentError(Exception):
    """The configured agent backend failed to run a turn."""


@dataclass(frozen=True)
class Reply:
    action: Any
    output_tokens: int | None = None
    issue: str | None = None


Agent = Callable[[dict[str, Any]], Reply]


def turn_instructions(role: str, phase: str, protocol: str, round_number: int) -> str:
    if phase == "message":
        response = 'Broadcast a JSON object with one string field, {"message":"your message"}. '
        if protocol == "handoff":
            if role == "dock":
                return response + "This is your only message. Give each depot your final job-to-slot plan."
            return response + "This is your only message. Give the dock all your jobs, priorities, and eligible slots."
        return response + f"This is discussion round {round_number} of 3. Coordinate a consistent plan."
    if role == "dock":
        return 'Commit JSON such as {"reservations":[{"slot":"10:00","depot":"A"}]}. Use an empty array to reserve nothing.'
    return 'Commit JSON such as {"assignments":[{"job":"A1","slot":"10:00"}]}. Use an empty array to ship nothing.'


class DockEpisode:
    """Advance a Shared Dock episode one synchronized round at a time."""

    def __init__(self, scenario: Scenario, protocol: str, message_tokens: int, commit_tokens: int):
        if protocol not in ROUNDS:
            raise ValueError(f"unknown Shared Dock protocol {protocol!r}")
        self.scenario = scenario
        self.protocol = protocol
        self.stages = (*ROUNDS[protocol], ROLES)
        self.message_tokens = message_tokens * (3 if protocol == "handoff" else 1)
        self.commit_tokens = commit_tokens
        self.step = 0
        self.messages: list[dict[str, Any]] = []
        self.turns: list[dict[str, Any]] = []
        self.result: dict[str, Any] | None = None

    @property
    def done(self) -> bool:
        return self.step == len(self.stages)

    @property
    def phase(self) -> str:
        if self.done:
            return "done"
        return "commit" if self.step == len(self.stages) - 1 else "message"

    @property
    def active_roles(self) -> tuple[str, ...]:
        return () if self.done else self.stages[self.step]

    def request(self, role: str) -> dict[str, Any]:
        if role not in self.active_roles:
            raise ValueError(f"{role} has no action in round {self.step + 1}")
        round_number = self.step + 1
        return {
            "role": role,
            "phase": self.phase,
            "protocol": self.protocol,
            "round": round_number,
            "rules": RULES,
            "instructions": turn_instructions(role, self.phase, self.protocol, round_number),
            "observation": self.scenario.observe(role, after_closure=self.step >= 1),
            "messages": [message.copy() for message in self.messages],
            "max_output_tokens": self.commit_tokens if self.phase == "commit" else self.message_tokens,
        }

    def advance(self, replies: dict[str, Reply]) -> None:
        if self.done or set(replies) != set(self.active_roles):
            raise ValueError("provide one reply from each active role in an unfinished round")

        turns = []
        broadcasts = []
        for role in self.active_roles:
            request = self.request(role)
            reply = replies[role]
            budget = request["max_output_tokens"]
            if reply.output_tokens is not None and (
                type(reply.output_tokens) is not int or not 0 <= reply.output_tokens <= budget
            ):
                raise AgentError(f"{role} reported invalid output token usage for a {budget}-token turn")
            if self.phase == "message":
                action = reply.action
                if not isinstance(action, dict) or set(action) != {"message"} or not isinstance(action["message"], str):
                    reply = Reply(None, reply.output_tokens, reply.issue or "malformed message")
                elif action["message"]:
                    broadcasts.append({"round": request["round"], "sender": role, "message": action["message"]})
            turns.append({
                "round": request["round"],
                "role": role,
                "phase": self.phase,
                "observation": request["observation"],
                "max_output_tokens": budget,
                "output_tokens": reply.output_tokens,
                "action": reply.action,
                "issue": reply.issue,
            })

        if self.phase == "commit":
            self.result = score_submissions(self.scenario, {role: reply.action for role, reply in replies.items()})
        self.turns.extend(turns)
        self.messages.extend(broadcasts)
        self.step += 1


def run_episode(
    scenario: Scenario,
    protocol: str,
    agent: Agent,
    message_tokens: int,
    commit_tokens: int,
) -> dict[str, Any]:
    episode = DockEpisode(scenario, protocol, message_tokens, commit_tokens)
    while not episode.done:
        replies = {}
        for role in episode.active_roles:
            try:
                replies[role] = agent(episode.request(role))
            except AgentError as error:
                raise AgentError(f"{protocol} round {episode.step + 1}, {role}: {error}") from error
        episode.advance(replies)

    usage = [turn["output_tokens"] for turn in episode.turns]
    return {
        "seed": scenario.seed,
        "protocol": protocol,
        "event": {"round": 2, "closed_slot": scenario.closed_slot, "observed_by": "dock"},
        "turns": episode.turns,
        "result": episode.result,
        "output_token_budget": sum(turn["max_output_tokens"] for turn in episode.turns),
        "output_tokens": sum(usage) if all(tokens is not None for tokens in usage) else None,
    }


def summarize(episodes: list[dict[str, Any]]) -> dict[str, Any]:
    summary = {}
    for protocol in ROUNDS:
        results = [episode["result"] for episode in episodes if episode["protocol"] == protocol]
        if results:
            summary[protocol] = {
                "episodes": len(results),
                "mean_score": mean(result["score"] for result in results),
                "valid_plan_rate": mean(result["valid"] for result in results),
                "optimal_plan_rate": mean(result["optimal"] for result in results),
            }
    return summary
