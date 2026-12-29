"""How much do the ChokePoint results depend on single people and on the threshold? Added after the results were known.

    python scripts/sensitivity_chokepoint.py            writes results/public/chokepoint_sensitivity.json

Descriptive: it changes no result, threshold, verdict or conclusion (docs/public_plan.md, last section). It reads only the saved
scores, after checking them against the committed SHA-256 record. No model runs. With nobody removed it must give the
official numbers of results/public/chokepoint.json, or it stops.
"""

import hashlib
import json
import sys
from pathlib import Path

import numpy as np

sys.path[:0] = [str(Path(__file__).resolve().parents[1] / "src"), str(Path(__file__).resolve().parent)]
from attendance.experiment import write_whole
from attendance.photos import ROOT, WORK, run_safely
from paired_stats import draw_people
from publicsets.chokepoint import people
from publicsets.data import CONFIG, ROOTS, labels
from publicsets.decide import best, choose_threshold, count, without_own_column
from publicsets.predict import table
from run_experiment import git
from run_public import RECORD
from score_public import KINDS, LETTERS, difference, summary

PAIR = ("0012", "0026")
CASES = {"without 0012": PAIR[:1], "without 0026": PAIR[1:], "without both": PAIR}


def without(data, enrolled, removed):
    """(scores, walkers, sessions) after the people in `removed` left the enrolled list and the walks."""
    scores, walkers, sessions = data
    keep = [i for i, p in enumerate(enrolled) if p not in removed]
    new = {old: i for i, old in enumerate(keep)}
    rows = np.array([w < 0 or w in new for w in walkers.tolist()])
    return scores[rows][:, keep], np.array([w if w < 0 else new[w] for w in walkers[rows].tolist()]), sessions[rows]


def threshold_setters(first, names, threshold):
    """The left-out passages of portal 1 whose highest similarity to anyone else is exactly the threshold: 'walker as other'."""
    scores, walkers, _ = first
    other, top = best(without_own_column(scores, walkers))
    return sorted({f"{names[w]} as {names[q]}" for w, q, s in zip(walkers, other, top) if s == threshold})


def remove(saved, enrolled, removed, intervals):
    """All models without some people: new thresholds from portal 1, then the errors at portal 2."""
    names = [p for p in enrolled if p not in removed]
    draws, report, errors = draw_people(len(names)), {"people_enrolled": len(names), "models": {}}, {}
    for m in LETTERS:
        first, second = (without(saved[m][portal], enrolled, removed) for portal in "12")
        threshold = choose_threshold(*first, len(names), CONFIG["chokepoint"]["threshold_limit"])
        errors[m] = count(*second, len(names), threshold)
        whole = summary(errors[m], draws)
        entry = {k: whole[k] if intervals else {n: whole[k][n] for n in ("count", "of", "rate")} for k in KINDS}
        report["models"][m] = {"threshold": threshold, "threshold_set_by": threshold_setters(first, names, threshold), **entry,
                               "unknown_accepted": {n: whole["unknown_accepted"][n] for n in ("count", "of")}}
    if intervals:
        report["missed_B_minus_A"] = difference(errors["B"]["missed"], errors["A"]["missed"], errors["A"]["passages"], draws)
    return report


def all_thresholds(data, names, keys):
    """Every count at portal 2 at every threshold where one of them changes, and the similarities that decide it."""
    scores, walkers, _ = data
    known, (person, top) = walkers >= 0, best(scores)
    own = np.where(person == walkers, top, -np.inf)[known]  # Not closest to themselves: missed at every threshold.
    other, left = best(without_own_column(scores[known], walkers[known]))
    unknown = top[~known]
    steps = sorted({-1.0, *(v for v in np.concatenate([own, left, unknown]).tolist() if v > -np.inf)})
    above = lambda values: len(values) - np.searchsorted(np.sort(values), steps, side="right")
    rows = [[t, *map(int, r)] for t, *r in zip(steps, len(own) - above(own), above(left), above(unknown))]
    enrolled_keys, unknown_keys = ([k for k, yes in zip(keys, side) if yes] for side in (known, ~known))
    self_scores = scores[known][np.arange(known.sum()), walkers[known]]
    self_scores = np.where(np.isnan(self_scores), np.inf, self_scores)
    a, b, c = int(self_scores.argmin()), int(unknown.argmax()), int(left.argmax())
    lowest_missed = lambda column: min(r[1] for r in rows if r[column] == 0)
    return {
        "lowest_similarity_of_an_enrolled_person_to_themselves": {"similarity": float(self_scores[a]), "passage": enrolled_keys[a]},
        "highest_similarity_of_an_unknown_person_to_anyone": {"similarity": float(unknown[b]), "passage": unknown_keys[b], "closest_person": names[person[~known][b]]},
        "highest_similarity_of_a_left_out_person_to_anyone_else": {"similarity": float(left[c]), "passage": enrolled_keys[c], "closest_person": names[other[c]]},
        "fewest_missed_with_no_left_out_passage_accepted": lowest_missed(2), "fewest_missed_with_no_unknown_passage_accepted": lowest_missed(3),
        "passages": {"enrolled": int(known.sum()), "unknown": int((~known).sum())},
        "columns": ["threshold", "missed", "left_out_accepted", "unknown_accepted"], "rows": rows}


def analyse(saved, enrolled, keys):
    """`saved`: {model: {"1": portal 1, "2": portal 2}}, each as (scores, walkers, sessions). `keys`: the passages of portal 2."""
    others = {p: remove(saved, enrolled, (p,), False) for p in enrolled if p not in PAIR}
    spread = {m: {k: [f([o["models"][m][k]["rate"] for o in others.values()]) for f in (min, max)] for k in KINDS} for m in LETTERS}
    return {
        "what": "Added on 2026-12-29, after the results were known. Descriptive: no test, no verdict, and no change to any result in chokepoint.json.",
        "people_removed": {"nobody (the official result)": remove(saved, enrolled, (), True), **{name: remove(saved, enrolled, gone, True) for name, gone in CASES.items()}},
        "each_other_person_removed": {"lowest_and_highest_rate": spread, **others},
        "all_thresholds_at_portal_2": {m: all_thresholds(saved[m]["2"], enrolled, keys) for m in LETTERS}}


def agrees(official, mine):
    """With nobody removed, every number must be the official one."""
    for m in LETTERS:
        theirs, ours = official["models"][m], mine["models"][m]
        if ours["threshold"] != theirs["threshold"] or any(ours[k] != theirs["portal 2, all cameras"][k] for k in KINDS) or any(
                ours["unknown_accepted"][n] != theirs["portal 2, all cameras"]["unknown_accepted"][n] for n in ("count", "of")):
            return False
    return mine["missed_B_minus_A"] == official["differences"]["B minus A"]["missed"]


def read_saved():
    record, passages = json.loads(git("show", f"HEAD:{RECORD}"))["runs"], labels(ROOTS["chokepoint"])
    enrolled, _ = people(passages)
    saved, parts = {}, {n: [p for p in passages if p.portal == n] for n in "12"}
    for m in LETTERS:
        saved[m] = {}
        for n in "12":
            name = f"chokepoint/portal{n}.csv"
            path = WORK / "runs/public_public" / m / name
            if hashlib.sha256(path.read_bytes()).hexdigest() != record[f"public_{m}"]["sha256"][name]:
                raise ValueError(f"{name} of model {m} is not the recorded file")
            saved[m][n] = table(path, parts[n], enrolled)
    return saved, enrolled, [p.key for p in parts["2"]]


def as_text(report):
    """JSON with one line for each row of the threshold tables."""
    curves = report["all_thresholds_at_portal_2"]
    rows = {f"@{m}@": c["rows"] for m, c in curves.items()}
    text = json.dumps({**report, "all_thresholds_at_portal_2": {m: {**c, "rows": f"@{m}@"} for m, c in curves.items()}}, indent=2)
    for mark, lines in rows.items():
        text = text.replace(f'"{mark}"', "[\n" + ",\n".join(json.dumps(r) for r in lines) + "\n]")
    return text + "\n"


def main():
    report = analyse(*read_saved())
    official = json.loads((ROOT / "results/public/chokepoint.json").read_text("utf-8"))
    if not agrees(official, report["people_removed"]["nobody (the official result)"]):
        raise ValueError("with nobody removed, the numbers are not the official ones")
    write_whole(ROOT / "results/public/chokepoint_sensitivity.json", as_text(report).encode())
    for name, case in report["people_removed"].items():
        d = case["missed_B_minus_A"]
        print(f"{name}: B minus A {100 * d['difference']:+.1f} points ({100 * d['bootstrap_95'][0]:+.1f} to {100 * d['bootstrap_95'][1]:+.1f})")
        for m, e in case["models"].items():
            print(f"  {m} threshold {e['threshold']:.4f} {e['threshold_set_by']}  missed {e['missed']['count']}/{e['missed']['of']} = {100 * e['missed']['rate']:.1f}% ({' to '.join(f'{100 * v:.1f}' for v in e['missed']['bootstrap_95'])}), "
                  f"falsely present {e['falsely_present']['count']}/{e['falsely_present']['of']}, left out {e['left_out']['count']}/{e['left_out']['of']}, unknown {e['unknown_accepted']['count']}/{e['unknown_accepted']['of']}")
    print("each other person removed, lowest and highest rate:", json.dumps(report["each_other_person_removed"]["lowest_and_highest_rate"]))
    for m, c in report["all_thresholds_at_portal_2"].items():
        print(m, {k: v for k, v in c.items() if k not in ("rows", "columns")}, len(c["rows"]), "rows")
    return 0


if __name__ == "__main__":
    sys.exit(run_safely(main))
