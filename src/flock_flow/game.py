"""Shared Dock scenarios and scoring."""

from dataclasses import dataclass
from functools import cache
from random import Random
from typing import Any


DEPOTS = ("A", "B")
ROLES = (*DEPOTS, "dock")


@dataclass(frozen=True)
class Job:
    id: str
    depot: str
    points: int
    eligible_slots: tuple[str, ...]

    def to_dict(self) -> dict[str, Any]:
        return {"id": self.id, "depot": self.depot, "points": self.points, "eligible_slots": list(self.eligible_slots)}


@dataclass(frozen=True)
class Scenario:
    seed: int
    slots: tuple[str, ...]
    closed_slot: str
    jobs: tuple[Job, ...]

    @property
    def open_slots(self) -> tuple[str, ...]:
        return tuple(slot for slot in self.slots if slot != self.closed_slot)

    def observe(self, role: str, after_closure: bool) -> dict[str, Any]:
        if role == "dock":
            return {
                "open_slots": list(self.open_slots if after_closure else self.slots),
                "closed_slot": self.closed_slot if after_closure else None,
            }
        return {
            "depot": role,
            "jobs": [job.to_dict() for job in self.jobs if job.depot == role],
        }


def optimal_schedule(jobs: tuple[Job, ...], slots: tuple[str, ...]) -> tuple[int, dict[str, str]]:
    """Solve maximum-weight matching using a bit mask of the slots already taken."""
    slot_bits = {slot: 1 << index for index, slot in enumerate(slots)}

    @cache
    def best(index: int, used: int) -> tuple[int, tuple[tuple[str, str], ...]]:
        if index == len(jobs):
            return 0, ()

        job = jobs[index]
        best_points, best_plan = best(index + 1, used)
        for slot in job.eligible_slots:
            bit = slot_bits.get(slot)
            if bit is None or used & bit:
                continue
            rest_points, rest_plan = best(index + 1, used | bit)
            if job.points + rest_points > best_points:
                best_points = job.points + rest_points
                best_plan = ((job.id, slot), *rest_plan)
        return best_points, best_plan

    points, plan = best(0, 0)
    return points, dict(plan)


def generate_scenario(seed: int) -> Scenario:
    if seed == 0:
        return Scenario(
            seed=0,
            slots=("09:00", "10:00", "11:00"),
            closed_slot="09:00",
            jobs=(
                Job("A1", "A", 10, ("10:00", "11:00")),
                Job("B1", "B", 9, ("09:00", "10:00")),
            ),
        )

    random = Random(seed)
    while True:
        slots = tuple(f"{hour:02d}:00" for hour in range(9, 9 + random.randint(4, 6)))
        jobs = []
        for depot in DEPOTS:
            for number in range(1, random.randint(3, 5) + 1):
                width = random.randint(1, 3)
                start = random.randrange(len(slots) - width + 1)
                jobs.append(Job(f"{depot}{number}", depot, random.randint(1, 15), slots[start:start + width]))

        scenario = Scenario(seed, slots, random.choice(slots), tuple(jobs))
        open_slots = set(scenario.open_slots)
        eligible = [
            open_slots.intersection(slot for job in jobs if job.depot == depot for slot in job.eligible_slots)
            for depot in DEPOTS
        ]
        if not eligible[0] & eligible[1]:
            continue
        before, _ = optimal_schedule(scenario.jobs, scenario.slots)
        after, _ = optimal_schedule(scenario.jobs, scenario.open_slots)
        if 0 < after < before:
            return scenario


def submission_rows(action: Any, key: str, columns: set[str]) -> list[dict[str, str]] | None:
    if not isinstance(action, dict) or set(action) != {key} or not isinstance(action[key], list):
        return None
    for row in action[key]:
        if not isinstance(row, dict) or set(row) != columns or not all(isinstance(value, str) for value in row.values()):
            return None
    return action[key]


def score_submissions(
    scenario: Scenario, actions: dict[str, Any], *, before_closure: bool = False,
) -> dict[str, Any]:
    open_slots = scenario.slots if before_closure else scenario.open_slots
    optimal_points, optimal_assignments = optimal_schedule(scenario.jobs, open_slots)
    if optimal_points == 0:
        raise ValueError("a scored scenario must have at least one feasible job")
    errors = []
    dock_rows = submission_rows(actions.get("dock"), "reservations", {"slot", "depot"})
    reservations = {}
    if dock_rows is None:
        errors.append("dock submitted malformed reservations")
    for row in dock_rows or []:
        slot, depot = row["slot"], row["depot"]
        if slot not in open_slots:
            errors.append(f"dock reserved unavailable slot {slot}")
        if depot not in DEPOTS:
            errors.append(f"dock reserved {slot} for unknown depot {depot}")
        if slot in reservations:
            errors.append(f"dock reserved {slot} more than once")
        reservations[slot] = depot

    jobs = {job.id: job for job in scenario.jobs}
    used_slots = set()
    used_jobs = set()
    points = 0
    for depot in DEPOTS:
        rows = submission_rows(actions.get(depot), "assignments", {"job", "slot"})
        if rows is None:
            errors.append(f"{depot} submitted malformed assignments")
        for row in rows or []:
            job_id, slot = row["job"], row["slot"]
            job = jobs.get(job_id)
            if job is None or job.depot != depot:
                errors.append(f"{depot} assigned unknown or unowned job {job_id}")
            else:
                if slot not in job.eligible_slots:
                    errors.append(f"{job_id} is ineligible for {slot}")
                points += job.points
            if slot not in open_slots:
                errors.append(f"{job_id} uses unavailable slot {slot}")
            if reservations.get(slot) != depot:
                errors.append(f"{job_id} lacks a reservation for depot {depot} at {slot}")
            if slot in used_slots:
                errors.append(f"{slot} was assigned more than once")
            if job_id in used_jobs:
                errors.append(f"{job_id} was assigned more than once")
            used_slots.add(slot)
            used_jobs.add(job_id)

    valid = not errors
    shipped_points = points if valid else 0
    return {
        "score": 100 * shipped_points / optimal_points,
        "valid": valid,
        "optimal": valid and points == optimal_points,
        "shipped_points": shipped_points,
        "optimal_points": optimal_points,
        "optimal_assignments": optimal_assignments,
        "errors": errors,
    }
