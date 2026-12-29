"""Calculate the ChokePoint sensitivity analysis again. Shares no code with src/ or scripts/. Needs only NumPy.

    python recount_sensitivity.py REPORT RUNS      chokepoint_sensitivity.json, and the folder with the runs A, B and C

Written before the results of the analysis were seen. Intervals use other random draws, so they may differ by up to 0.7 points.
"""

import csv
import json
import sys
from pathlib import Path

import numpy as np

report, runs = json.loads(Path(sys.argv[1]).read_text("utf-8")), Path(sys.argv[2])
problems, checked, rng = [], 0, np.random.default_rng(11)


def same(name, mine, theirs, tolerance=1e-9):
    global checked
    checked += 1
    if np.shape(mine) != np.shape(theirs) or np.abs(np.subtract(mine, theirs, dtype=float)).max(initial=0) > tolerance:
        problems.append(f"{name}: recount {mine}, script {theirs}")


def load(model, portal):
    """[(walker, session without the take, {enrolled person: similarity})]"""
    with open(runs / model / f"chokepoint/portal{portal}.csv", encoding="utf-8") as stream:
        return [(r["photo_id"][:4], r["photo_id"][5:].split(".")[0], {k: float(v) for k, v in r.items() if k != "photo_id"}) for r in csv.DictReader(stream)]


def reduce(data, removed):
    return [(w, s, {k: v for k, v in sims.items() if k not in removed}) for w, s, sims in data if w not in removed]


def top(sims):
    return max(sims.items(), key=lambda item: item[1], default=("", -9.0))


def prepare(data):
    """(walker, session, known, closest person, similarity, highest similarity to anyone else), one row per passage."""
    out = []
    for w, s, sims in data:
        person, value = top(sims)
        out.append((w, s, w in sims, person, value, top({k: v for k, v in sims.items() if k != w})[1]))
    return out


def counts(rows, people, t):
    missed = {p: 0 for p in people}
    total, left, unknown, unknowns, marks = dict(missed), 0, 0, 0, set()
    for w, s, known, person, value, other in rows:
        if known:
            total[w] += 1
            missed[w] += not (person == w and value > t)
            left += other > t
        else:
            unknowns += 1
            unknown += value > t
        if value > t and person != w:
            marks.add((s, person))
    cells = len({r[1] for r in rows}) * len(people)
    return missed, total, (sum(missed.values()), sum(total.values())), (len(marks), cells), (left, sum(total.values())), (unknown, unknowns)


def lowest_threshold(rows, people):
    """Both counts fall as the threshold rises, so a search by halves over every similarity that occurs finds the lowest one."""
    values = sorted({r[4] for r in rows} | {r[5] for r in rows})
    fine = lambda t: (lambda c: c[4][0] <= 0.01 * c[4][1] and c[3][0] <= 0.01 * c[3][1])(counts(rows, people, t))
    low, high = 0, len(values) - 1
    while low < high:
        middle = (low + high) // 2
        low, high = (low, middle) if fine(values[middle]) else (middle + 1, high)
    return values[low]


def interval(change, total):
    weights = rng.multinomial(len(total), np.full(len(total), 1 / len(total)), 40000)
    return np.quantile((weights @ np.array(change, float)) / (weights @ np.array(total, float)), [0.025, 0.975])


data = {m: {n: load(m, n) for n in "12"} for m in "ABC"}
everyone = sorted(data["A"]["1"][0][2])
named = {"nobody (the official result)": (), "without 0012": ("0012",), "without 0026": ("0026",), "without both": ("0012", "0026")}
cases = [(name, gone, report["people_removed"][name]) for name, gone in named.items()]
cases += [(p, (p,), report["each_other_person_removed"][p]) for p in everyone if p not in ("0012", "0026")]
rates = {m: [] for m in "ABC"}
for name, gone, theirs in cases:
    people, missed = [p for p in everyone if p not in gone], {}
    same(f"{name} people", len(people), theirs["people_enrolled"])
    for m in "ABC":
        first, second = (prepare(reduce(data[m][n], gone)) for n in "12")
        t, e = lowest_threshold(first, people), theirs["models"][m]
        missed[m], total, *four = counts(second, people, t)
        same(f"{name} {m} threshold", t, e["threshold"])
        for kind, mine in zip(("missed", "falsely_present", "left_out", "unknown_accepted"), four):
            same(f"{name} {m} {kind}", mine, (e[kind]["count"], e[kind]["of"]))
        if name in named:
            same(f"{name} {m} missed interval", interval(list(missed[m].values()), list(total.values())), e["missed"]["bootstrap_95"], 0.007)
        else:
            rates[m].append(four[0][0] / four[0][1])
    if name in named:
        change, d = [missed["B"][p] - missed["A"][p] for p in people], theirs["missed_B_minus_A"]
        same(f"{name} difference", sum(change) / sum(total.values()), d["difference"])
        same(f"{name} difference interval", interval(change, list(total.values())), d["bootstrap_95"], 0.007)
for m in "ABC":
    same(f"{m} range", (min(rates[m]), max(rates[m])), report["each_other_person_removed"]["lowest_and_highest_rate"][m]["missed"])
    rows, theirs = prepare(data[m]["2"]), report["all_thresholds_at_portal_2"][m]
    own = min(dict(sims)[w] for w, _, sims in data[m]["2"] if w in sims)
    same(f"{m} similarities", (own, max(r[4] for r in rows if not r[2]), max(r[5] for r in rows if r[2])), tuple(theirs[k]["similarity"] for k in (
        "lowest_similarity_of_an_enrolled_person_to_themselves", "highest_similarity_of_an_unknown_person_to_anyone", "highest_similarity_of_a_left_out_person_to_anyone_else")))
    steps = {-1.0} | {v for r in rows for v in ((r[4], r[5]) if r[2] else (r[4],))}
    same(f"{m} number of thresholds", len(steps), len(theirs["rows"]))
    for t, *three in theirs["rows"]:
        c = counts(rows, everyone, t)
        same(f"{m} at {t}", (c[2][0], c[4][0], c[5][0]), tuple(three))
    same(f"{m} fewest missed", tuple(min(r[1] for r in theirs["rows"] if r[i] == 0) for i in (2, 3)), (theirs["fewest_missed_with_no_left_out_passage_accepted"], theirs["fewest_missed_with_no_unknown_passage_accepted"]))
print(f"{checked - len(problems)} of {checked} comparisons agree")
print("\n".join(problems[:20]))
sys.exit(bool(problems))
