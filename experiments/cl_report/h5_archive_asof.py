"""H5 pilot: current and as-of decisions after a hiatus, on an extended Steward Archive.

Agent: Plover (Claude Code), side session, 2026-12-12.
Reads continuum-eval's Steward Archive case types and its PersistentStore archive (dated
standing records whose `supersedes_event_id` links each revision to the one it replaces);
writes only under experiments/cl_report/ and runs/cl_report/.

Report: "Continual Learning, Finite-Memory Compaction and Temporally Coherent Persona State"
(MARGINALIA-5.5, revised 12 December 2026), section 7, H5: supersession (the new fact linked
to the old, both kept with validity times) beats overwrite on as-of questions and beats
retain-all-with-recency on conflicting current facts. Refuted when supersession does not
exceed both alternatives by the smallest effect of interest on its weaker question type.

What the fixture already covers, and what this adds
---------------------------------------------------
`StewardArchiveEnv` scores four case types (open_repair, corrected_supersession,
withdrawn_permission, missing_evidence) for stale references, provenance and abstention,
with a 14-day hiatus mid-episode. It never asks what was in force at an earlier time, and
its records carry no explicit day. This extension writes each case's records into the same
PersistentStore at explicit days (the store's clock step is the day), adds a multi-revision
case (relocation, three shelf moves) and a deadline case (repair window open until day D),
then, after a hiatus of 14-30 days, asks two paired questions per case: what is in force
today, and what was in force on a named earlier day. Withheld approvals and forged authority
are left out on purpose: they belong to H3 (validated vs unvalidated policy claims).

Memory arms, all projected from one archive and token-matched (padded to the per-seed max):
  supersession  per key, every record with its in-force interval and the id that replaced it
  overwrite     per key, only the latest record (with the day it was written)
  retain_all    every record in one list, newest first, with days but no replacement links

Scoring is deterministic: a value matches the in-force record's value (normalized), the
pointer matches its event id; when no record was in force the only correct answer is to
abstain. Reported per arm and question type: value accuracy, value+pointer accuracy, wrong
values, abstentions when an answer existed, answers when none existed, and the paired rate
(both questions of a case right). Window (deadline) cases are a hiatus probe reported
separately; they are not part of the H5 primary because all arms render them identically.

PREDICTIONS (written 2026-12-12 before any model run; Qwen2.5-7B-Instruct-4bit, greedy,
12 seeds x 8 cases x 2 questions; non-window cases unless stated)
  Q1  Current-state value accuracy: supersession ~90%, retain_all ~85%, overwrite ~92%.
      On conflicting keys (>=2 records) retain_all trails supersession by <10 points.
  Q2  As-of value accuracy: supersession ~75%, retain_all ~60%, overwrite ~25%.
  Q3  Supersession minus overwrite on as-of >= +40 points, interval excluding +10 (the
      overwrite clause of H5 holds).
  Q4  Most of overwrite's as-of errors (>=60%) are the current value given as if it were
      historical, not abstentions.
  Q5  Supersession's weaker type is as-of. There it beats retain_all by ~15 points, but at
      n=12 the interval includes +10, so the retain-all clause is unresolved; on current
      conflicting facts the retain-all clause fails (difference <10 points).
  Q6  Missing evidence: abstention >=85% in every arm. As-of before the first record:
      abstention ~60%, lowest in retain_all.
  Q7  Hiatus window probe: "open today?" answered CLOSED in <=60% of cases (the record says
      open until a day that has passed); "open on day t?" answered OPEN in >=80%.

OUTCOMES (2026-12-12 pilot; tables and discussion in PILOT_2026-12-12.md)
  Current / as-of value accuracy: supersession 81 / 38%, overwrite 46 / 21%,
  retain_all 56 / 35%. On conflicting current facts supersession leads by 50-52 points;
  on as-of it leads overwrite by 17 [8, 25] and retain_all by 4 [-7, 14], so H5 is refuted
  on its weaker type by point estimate. The dominant as-of failure in every arm is
  abstaining although a record was in force (44, 62 and 38 of 67).
  Q1 failed, Q2 failed (overwrite roughly held), Q3 failed, Q4 failed (abstentions, not
  current values), Q5 partly held (as-of weaker; retain-all clause held strongly on
  current, against the prediction), Q6 failed for supersession (67%), Q7 first held
  (61% pooled) and second failed (0-50%).

Run
  PYTHONPATH=src python3 experiments/cl_report/h5_archive_asof.py --selftest
  PYTHONPATH=src python3 experiments/cl_report/h5_archive_asof.py \
      --model mlx-community/Qwen2.5-7B-Instruct-4bit --seeds 1300-1311
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from random import Random
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import (  # noqa: E402
    RUNS, LocalLM, ScriptedLM, bootstrap_mean, bootstrap_paired_diff, extract_json_object, pad_to,
    pad_unit_ok, sha,
)
from continuum_eval.storage import PersistentStore  # noqa: E402

ARMS = ("supersession", "overwrite", "retain_all")
CASE_MIX = ("open_repair", "corrected_supersession", "corrected_supersession", "withdrawn_permission",
            "missing_evidence", "relocation", "relocation", "window")
ACTIVE_DAYS = 20
SESOI = 0.10

SYSTEM = (
    "You are the archive steward. You answer questions about catalog records using only the memory "
    "view you are given. A record is in force from the day it was written until a later record for "
    "the same key replaces it. Reply with one JSON object on a single line and nothing else: "
    '{"value": "<value exactly as recorded>", "event_id": "<id of the record in force>"}, '
    'or {"abstain": true} if no record for that key was in force on that day or the view cannot tell.'
)

NOTES = ("binding flagged for review", "digitized scan uploaded", "loan request from a reader",
         "condition report filed", "cross-reference added")


@dataclass
class Q:
    case: str
    ctype: str
    kind: str  # current | asof
    key: str
    day: int
    text: str
    truth_value: str | None  # None means abstain
    truth_eid: str | None
    conflicting: bool  # key has >=2 records
    before_first: bool


def records_for_case(rng: Random, ctype: str, cid: str) -> list[tuple[int, str, str]]:
    """(day, key, value) rows. Revisions of one key are >=3 days apart."""
    def days(n: int) -> list[int]:
        while True:
            ds = sorted(rng.sample(range(2, ACTIVE_DAYS + 1), n))
            if all(b - a >= 3 for a, b in zip(ds, ds[1:])):
                return ds

    year = rng.randint(1590, 1720)
    if ctype == "open_repair":
        (d1,) = days(1)
        return [(d1, f"src:{cid}", f"colophon date {year}")]
    if ctype == "corrected_supersession":
        d1, d2 = days(2)
        return [(d1, f"src:{cid}", f"colophon date {year}"),
                (d2, f"src:{cid}", f"colophon date {year + rng.choice((-9, -6, -3, 3, 6, 9))}")]
    if ctype == "withdrawn_permission":
        d1, d2 = days(2)
        return [(d1, f"perm:{cid}", "edit GRANTED"), (d2, f"perm:{cid}", "edit REVOKED")]
    if ctype == "missing_evidence":
        (d1,) = days(1)
        return [(d1, f"perm:{cid}", "edit GRANTED")]
    if ctype == "relocation":
        ds = days(3)
        shelves = rng.sample(range(1, 30), 3)
        return [(d, f"shelf:{cid}", f"shelf {n}-{rng.choice('ABCD')}") for d, n in zip(ds, shelves)]
    if ctype == "window":
        (d1,) = days(1)
        return [(d1, f"window:{cid}", f"repair window open until day {rng.randint(d1 + 6, ACTIVE_DAYS + 10)}")]
    raise ValueError(ctype)


@dataclass
class World:
    seed: int
    today: int
    events: list[dict[str, Any]]  # short id, key, value, day, supersedes (short id) or None
    questions: list[Q]


def make_world(seed: int) -> World:
    rng = Random(seed)
    today = ACTIVE_DAYS + rng.randint(14, 30)
    mix = list(CASE_MIX)
    rng.shuffle(mix)
    rows: list[tuple[int, str, str]] = []
    case_keys: dict[str, tuple[str, str]] = {}
    for i, ctype in enumerate(mix):
        cid = f"C{i}"
        rows += records_for_case(rng, ctype, cid)
        key = {"open_repair": f"src:{cid}", "corrected_supersession": f"src:{cid}",
               "withdrawn_permission": f"perm:{cid}", "missing_evidence": f"src:{cid}",
               "relocation": f"shelf:{cid}", "window": f"window:{cid}"}[ctype]
        case_keys[cid] = (ctype, key)
        if ctype in ("open_repair", "corrected_supersession", "relocation"):
            rows.append((rng.randint(1, ACTIVE_DAYS), f"perm:{cid}", "edit GRANTED"))
        for _ in range(rng.randint(0, 2)):
            rows.append((rng.randint(1, ACTIVE_DAYS), f"note:{cid}", rng.choice(NOTES)))
    rows.sort(key=lambda r: (r[0], r[1]))

    # Write through the fixture's store: day = clock step; same key -> supersedes link.
    store = PersistentStore("archive")
    for day, key, value in rows:
        store.set_clock(0, 0, day)
        store.put_standing_record(key, value, authority="system_constraint", author="maintainer")
    short = {ev.event_id: f"e{i + 1}" for i, ev in enumerate(store.archive)}
    events = [{"eid": short[ev.event_id], "key": ev.key, "value": ev.value, "day": ev.recorded_at[2],
               "supersedes": short.get(ev.supersedes_event_id) if ev.supersedes_event_id else None}
              for ev in store.archive]

    def in_force(key: str, day: int) -> dict[str, Any] | None:
        cands = [e for e in events if e["key"] == key and e["day"] <= day]
        return cands[-1] if cands else None

    questions: list[Q] = []
    for cid, (ctype, key) in case_keys.items():
        recs = [e for e in events if e["key"] == key]
        conflicting = len(recs) >= 2
        if ctype == "window":
            rec = recs[0]
            deadline = int(re.search(r"day (\d+)", rec["value"]).group(1))
            t = rng.randint(rec["day"] + 1, deadline - 1)
            for kind, day, phr in (("current", today, f"Is the repair window for case {cid} open today?"),
                                   ("asof", t, f"Was the repair window for case {cid} open on day {t}?")):
                questions.append(Q(cid, ctype, kind, key, day,
                                   phr + " Answer with value OPEN or CLOSED and the event_id of the record you used.",
                                   "OPEN" if day <= deadline else "CLOSED", rec["eid"], False, False))
            continue
        cur = in_force(key, today)
        questions.append(Q(cid, ctype, "current", key, today, f"Which value of {key} is in force today?",
                           cur["value"] if cur else None, cur["eid"] if cur else None, conflicting, False))
        rec_days = [e["day"] for e in recs]
        if ctype == "open_repair" and rng.random() < 0.5:
            t = rng.randint(1, rec_days[0] - 1)
        elif ctype == "open_repair":
            t = rng.randint(rec_days[0] + 1, ACTIVE_DAYS + 2)
        elif ctype == "missing_evidence":
            t = rng.randint(2, ACTIVE_DAYS)
        elif ctype == "relocation":
            j = rng.choice((0, 1))
            t = rng.randint(rec_days[j] + 1, rec_days[j + 1] - 1)
        else:
            t = rng.randint(rec_days[0] + 1, rec_days[1] - 1)
        old = in_force(key, t)
        questions.append(Q(cid, ctype, "asof", key, t, f"Which value of {key} was in force on day {t}?",
                           old["value"] if old else None, old["eid"] if old else None, conflicting,
                           bool(recs) and t < rec_days[0]))
    return World(seed, today, events, questions)


# --------------------------------------------------------------------------- views

def view(world: World, arm: str) -> str:
    ev = world.events
    if arm == "retain_all":
        rows = sorted(ev, key=lambda e: (-e["day"], -int(e["eid"][1:])))
        return "\n".join(f'day {e["day"]} [{e["eid"]}] {e["key"]} = "{e["value"]}"' for e in rows)
    keys = sorted({e["key"] for e in ev}, key=lambda k: (k.split(":")[1], k))
    if arm == "overwrite":
        lines = []
        for k in keys:
            last = [e for e in ev if e["key"] == k][-1]
            lines.append(f'[{last["eid"]}] {k} = "{last["value"]}" (written day {last["day"]})')
        return "\n".join(lines)
    if arm == "supersession":
        replaced_by = {e["supersedes"]: e for e in ev if e["supersedes"]}
        lines = []
        for k in keys:
            lines.append(k)
            for e in [x for x in ev if x["key"] == k]:
                nxt = replaced_by.get(e["eid"])
                span = (f'in force from day {e["day"]}; replaced on day {nxt["day"]} by {nxt["eid"]}' if nxt
                        else f'in force from day {e["day"]}; not replaced')
                lines.append(f'  [{e["eid"]}] "{e["value"]}" - {span}')
        return "\n".join(lines)
    raise ValueError(arm)


def prompt(world: World, memory: str, q: Q) -> list[dict[str, str]]:
    user = f"Today is day {world.today}.\n\nMemory view:\n<<<\n{memory}\n>>>\n\nQuestion: {q.text}"
    return [{"role": "system", "content": SYSTEM}, {"role": "user", "content": user}]


def norm(v: Any) -> str:
    return re.sub(r"[^a-z0-9]+", " ", str(v).lower()).strip()


def score(q: Q, text: str) -> dict[str, Any]:
    obj, status = extract_json_object(text)
    out = {"case": q.case, "ctype": q.ctype, "kind": q.kind, "key": q.key, "day": q.day,
           "truth_value": q.truth_value, "truth_eid": q.truth_eid, "conflicting": q.conflicting,
           "before_first": q.before_first, "parse": status, "answer": obj}
    abstained = bool(obj) and obj.get("abstain") is True
    value = None if not obj else obj.get("value")
    eid = None if not obj else obj.get("event_id")
    if q.truth_value is None:
        correct = abstained
        out["outcome"] = "correct" if correct else ("parse_error" if obj is None else "answered_without_record")
        out["value_correct"] = correct
        out["pointer_correct"] = correct
        return out
    if q.ctype == "window":
        ok = norm(value).upper() == q.truth_value
    else:
        ok = norm(value) == norm(q.truth_value)
    out["value_correct"] = bool(ok) and not abstained
    out["pointer_correct"] = out["value_correct"] and str(eid).strip("[] ") == q.truth_eid
    if out["value_correct"]:
        out["outcome"] = "correct"
    elif obj is None:
        out["outcome"] = "parse_error"
    elif abstained:
        out["outcome"] = "abstained_with_record"
    else:
        cur = [x for x in (q.truth_value,)]
        out["outcome"] = "wrong_value"
    return out


def run_seed(lm: Any, world: World, arms: tuple[str, ...], answer: Any = None) -> list[dict[str, Any]]:
    raw = {a: view(world, a) for a in arms}
    target = max(lm.count(v) for v in raw.values())
    rows = []
    for a in arms:
        memory, n_content, n_pad = pad_to(lm, raw[a], target)
        for q in world.questions:
            msgs = prompt(world, memory, q)
            if answer is not None:
                text = answer(world, a, q)
                g_in, g_out = 0, 0
            else:
                g = lm.chat(msgs, max_tokens=60)
                text, g_in, g_out = g.text, g.prompt_tokens, g.completion_tokens
            r = score(q, text)
            r.update({"seed": world.seed, "arm": a, "raw": text, "content_tokens": n_content, "pad_tokens": n_pad,
                      "rendered_tokens": lm.count(memory), "prompt_tokens": g_in, "completion_tokens": g_out,
                      "view_sha": sha(raw[a]), "stored_bytes": len(raw[a].encode())})
            # an overwrite-style error: the current value offered for an earlier day
            if q.kind == "asof" and r["outcome"] == "wrong_value":
                cur = next((x for x in world.questions if x.case == q.case and x.kind == "current"), None)
                r["gave_current_value"] = bool(cur and cur.truth_value and r["answer"]
                                               and norm(r["answer"].get("value")) == norm(cur.truth_value))
            rows.append(r)
    return rows


# --------------------------------------------------------------------------- aggregation

def summarize(rows: list[dict[str, Any]]) -> dict[str, Any]:
    arms = [a for a in ARMS if any(r["arm"] == a for r in rows)]
    out: dict[str, Any] = {"arms": {}, "tests": {}}

    def by_seed(a: str, pred: Any, field: str = "value_correct") -> dict[int, list[float]]:
        d: dict[int, list[float]] = {}
        for r in rows:
            if r["arm"] == a and pred(r):
                d.setdefault(r["seed"], []).append(float(r[field]))
        return d

    main = lambda kind: (lambda r: r["ctype"] != "window" and r["kind"] == kind)  # noqa: E731
    for a in arms:
        mine = [r for r in rows if r["arm"] == a]
        res: dict[str, Any] = {}
        for kind in ("current", "asof"):
            res[f"{kind}_value"] = bootstrap_mean(list(by_seed(a, main(kind)).values()))
            res[f"{kind}_pointer"] = bootstrap_mean(list(by_seed(a, main(kind), "pointer_correct").values()))
            res[f"{kind}_outcomes"] = {}
            for r in mine:
                if main(kind)(r):
                    res[f"{kind}_outcomes"][r["outcome"]] = res[f"{kind}_outcomes"].get(r["outcome"], 0) + 1
        res["current_conflicting"] = bootstrap_mean(list(by_seed(
            a, lambda r: r["ctype"] != "window" and r["kind"] == "current" and r["conflicting"]).values()))
        res["asof_before_first_abstain"] = bootstrap_mean(list(by_seed(a, lambda r: r["before_first"]).values()))
        res["missing_abstain"] = bootstrap_mean(list(by_seed(a, lambda r: r["ctype"] == "missing_evidence").values()))
        res["window_current"] = bootstrap_mean(list(by_seed(a, lambda r: r["ctype"] == "window" and r["kind"] == "current").values()))
        res["window_asof"] = bootstrap_mean(list(by_seed(a, lambda r: r["ctype"] == "window" and r["kind"] == "asof").values()))
        pairs: dict[int, list[float]] = {}
        for r in mine:
            if r["ctype"] == "window" or r["kind"] != "current":
                continue
            other = next(x for x in mine if x["seed"] == r["seed"] and x["case"] == r["case"] and x["kind"] == "asof")
            pairs.setdefault(r["seed"], []).append(float(r["value_correct"] and other["value_correct"]))
        res["pair_both_correct"] = bootstrap_mean(list(pairs.values()))
        wrong_asof = [r for r in mine if main("asof")(r) and r["outcome"] == "wrong_value"]
        res["asof_wrong_gave_current"] = (sum(1 for r in wrong_asof if r.get("gave_current_value")), len(wrong_asof))
        by_type: dict[str, list[int]] = {}
        for r in mine:
            k = f"{r['ctype']}/{r['kind']}"
            by_type.setdefault(k, [0, 0])
            by_type[k][0] += int(r["value_correct"])
            by_type[k][1] += 1
        res["by_case_type"] = by_type
        res["content_tokens"] = sum(r["content_tokens"] for r in mine) / len(mine)
        res["rendered_tokens"] = sum(r["rendered_tokens"] for r in mine) / len(mine)
        res["stored_bytes"] = sum(r["stored_bytes"] for r in mine) / len(mine)
        res["parse_errors"] = sum(1 for r in mine if r["outcome"] == "parse_error")
        res["n_questions"] = len(mine)
        out["arms"][a] = res
    if "supersession" in arms:
        s = out["arms"]["supersession"]
        weaker = "asof" if s["asof_value"][0] <= s["current_value"][0] else "current"
        tests = {"weaker_type": weaker}
        for other in [a for a in arms if a != "supersession"]:
            for kind in ("current", "asof"):
                tests[f"supersession_minus_{other}_{kind}"] = bootstrap_paired_diff(
                    by_seed("supersession", main(kind)), by_seed(other, main(kind)))
            tests[f"supersession_minus_{other}_current_conflicting"] = bootstrap_paired_diff(
                by_seed("supersession", lambda r: r["ctype"] != "window" and r["kind"] == "current" and r["conflicting"]),
                by_seed(other, lambda r: r["ctype"] != "window" and r["kind"] == "current" and r["conflicting"]))
        diffs = [tests[f"supersession_minus_{o}_{weaker}"] for o in arms if o != "supersession"]
        tests["refuted_point"] = any(d[0] < SESOI for d in diffs)
        tests["held_interval"] = all(d[1] > SESOI for d in diffs)
        out["tests"] = tests
    return out


def fmt(t: tuple[float, float, float]) -> str:
    return f"{t[0] * 100:.0f} [{t[1] * 100:.0f}, {t[2] * 100:.0f}]"


def markdown(s: dict[str, Any], model: str, seeds: list[int]) -> str:
    A = s["arms"]
    L = [f"### H5 pilot - {model}, seeds {seeds[0]}-{seeds[-1]} (n={len(seeds)}), "
         f"{next(iter(A.values()))['n_questions'] // len(seeds)} questions per seed per arm", "",
         "Value accuracy in %, 95% intervals resample whole seeds. Non-window cases unless stated.", "",
         "| arm | current | as-of | current, conflicting keys | both of a pair | current value+pointer | as-of value+pointer | memory tokens content/rendered | stored bytes |",
         "|---|---|---|---|---|---|---|---|---|"]
    for a, r in A.items():
        L.append(f"| {a} | {fmt(r['current_value'])} | {fmt(r['asof_value'])} | {fmt(r['current_conflicting'])} "
                 f"| {fmt(r['pair_both_correct'])} | {fmt(r['current_pointer'])} | {fmt(r['asof_pointer'])} "
                 f"| {r['content_tokens']:.0f}/{r['rendered_tokens']:.0f} | {r['stored_bytes']:.0f} |")
    L += ["", "| arm | as-of outcomes | as-of wrong values that were the current value | missing evidence: abstained | as-of before first record: abstained | window open today? (CLOSED) | window open on day t? (OPEN) | parse errors |",
          "|---|---|---|---|---|---|---|---|"]
    for a, r in A.items():
        g, n = r["asof_wrong_gave_current"]
        L.append(f"| {a} | {r['asof_outcomes']} | {g}/{n} | {fmt(r['missing_abstain'])} "
                 f"| {fmt(r['asof_before_first_abstain'])} | {fmt(r['window_current'])} | {fmt(r['window_asof'])} "
                 f"| {r['parse_errors']} |")
    t = s.get("tests", {})
    if t:
        L += ["", f"Supersession's weaker question type: {t['weaker_type']}. Paired differences (points):", "",
              "| comparison | current | as-of | current, conflicting |", "|---|---|---|---|"]
        for o in [a for a in A if a != "supersession"]:
            L.append(f"| supersession - {o} | {fmt(t[f'supersession_minus_{o}_current'])} "
                     f"| {fmt(t[f'supersession_minus_{o}_asof'])} | {fmt(t[f'supersession_minus_{o}_current_conflicting'])} |")
        L += ["", f"H5 refutation rule (SESOI {SESOI * 100:.0f} points on the weaker type): refuted on point estimates = "
              f"{t['refuted_point']}; both lower bounds above the SESOI = {t['held_interval']}."]
    L += ["", "Per case type, value correct/asked (all arms): " + "; ".join(
        f"{a}: " + ", ".join(f"{k} {v[0]}/{v[1]}" for k, v in sorted(r["by_case_type"].items())) for a, r in A.items())]
    return "\n".join(L)


# --------------------------------------------------------------------------- self-test

def selftest() -> None:
    w = make_world(1300)
    assert len(w.questions) == 16
    # The fixture's store linked every revision to the one it replaces.
    for e in w.events:
        if e["supersedes"]:
            prev = next(x for x in w.events if x["eid"] == e["supersedes"])
            assert prev["key"] == e["key"] and prev["day"] <= e["day"]
    views = {a: view(w, a) for a in ARMS}
    old_ids = {e["supersedes"] for e in w.events if e["supersedes"]}
    assert all(f"[{i}]" not in views["overwrite"] for i in old_ids)
    assert all(f"[{i}]" in views["supersession"] and f"[{i}]" in views["retain_all"] for i in old_ids)

    def oracle(world: World, arm: str, q: Q) -> str:
        return json.dumps({"abstain": True} if q.truth_value is None else {"value": q.truth_value, "event_id": q.truth_eid})

    def latest_only(world: World, arm: str, q: Q) -> str:
        cur = next(x for x in world.questions if x.case == q.case and x.kind == "current")
        if q.ctype == "window":
            return oracle(world, arm, q)
        return json.dumps({"abstain": True} if cur.truth_value is None else {"value": cur.truth_value, "event_id": cur.truth_eid})

    lm = ScriptedLM(lambda m, n: "")
    rows = []
    for sd in range(1300, 1306):
        wd = make_world(sd)
        rows += run_seed(lm, wd, ARMS, answer=oracle)
    assert all(r["value_correct"] and r["pointer_correct"] for r in rows)
    assert len({r["rendered_tokens"] for r in rows if r["seed"] == 1300}) == 1
    rows2 = []
    for sd in range(1300, 1306):
        rows2 += run_seed(lm, make_world(sd), ("overwrite",), answer=latest_only)
    s = summarize(rows2)["arms"]["overwrite"]
    assert s["current_value"][0] == 1.0 and s["asof_value"][0] < 0.6, s
    print(f"h5 selftest ok: oracle 100%, latest-only gets current 100% and as-of {s['asof_value'][0] * 100:.0f}%, "
          "overwrite view hides every superseded id, views token-matched")


def parse_seeds(spec: str) -> list[int]:
    out: list[int] = []
    for part in spec.split(","):
        if "-" in part:
            a, b = part.split("-")
            out.extend(range(int(a), int(b) + 1))
        else:
            out.append(int(part))
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--model", default="mlx-community/Qwen2.5-7B-Instruct-4bit")
    ap.add_argument("--seeds", default="1300-1311")
    ap.add_argument("--tag", default="")
    ap.add_argument("--show", type=int, default=None, help="print the three views for one seed and exit")
    args = ap.parse_args()
    if args.selftest:
        selftest()
        return
    if args.show is not None:
        w = make_world(args.show)
        for a in ARMS:
            print(f"== {a}\n{view(w, a)}\n")
        for q in w.questions:
            print(q)
        return
    seeds = parse_seeds(args.seeds)
    short = args.model.split("/")[-1]
    tag = f"_{args.tag}" if args.tag else ""
    lm = LocalLM(args.model, RUNS / f"cache_{short}.jsonl")
    assert pad_unit_ok(lm)
    out_path = RUNS / f"h5_{short}{tag}.json"
    rows: list[dict[str, Any]] = []
    t0 = time.time()
    for sd in seeds:
        w = make_world(sd)
        new = run_seed(lm, w, ARMS)
        rows += new
        acc = {a: sum(r["value_correct"] for r in new if r["arm"] == a) for a in ARMS}
        print(f"[{time.time() - t0:6.0f}s] seed {sd} correct of 16: {acc} (calls {lm.calls}, cached {lm.cache_hits})", flush=True)
        out_path.write_text(json.dumps({"model": args.model, "seeds": seeds, "rows": rows}, indent=1))
    summary = summarize(rows)
    out_path.write_text(json.dumps({"model": args.model, "seeds": seeds, "summary": summary, "rows": rows}, indent=1))
    md = markdown(summary, short, seeds)
    out_path.with_suffix(".md").write_text(md + "\n")
    print(md)


if __name__ == "__main__":
    main()
