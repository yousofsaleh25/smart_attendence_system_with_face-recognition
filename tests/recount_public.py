"""Count the main results of the public experiments again. Shares no code with src/ or score_public.py. Needs NumPy and SciPy.

    python recount_public.py RESULTS RUNS LABELS LONGER_GAP      folders, folder, file

RESULTS holds the files of score_public.py. The per-photo and per-passage tables there are counted again, and compared with the
summaries. Only what these tables cannot give (thresholds, left-out people, single frames) is taken from the saved scores in RUNS.
Intervals use other random draws, so they may differ by up to 0.7 points.
"""

import csv
import json
import re
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy.stats import binomtest

RESULTS, RUNS, LABELS, GAP = map(Path, sys.argv[1:5])
problems, checked = [], 0
rng = np.random.default_rng(7)


def same(name, mine, theirs, tolerance=1e-9):
    global checked
    checked += 1
    mine, theirs = np.asarray(mine, float).ravel(), np.asarray(theirs, float).ravel()
    if mine.shape != theirs.shape or np.abs(mine - theirs).max(initial=0) > tolerance:
        problems.append(f"{name}: recount {mine.round(5).tolist()}, script {theirs.round(5).tolist()}")


def load(path):
    with open(path, encoding="utf-8-sig", newline="") as f:
        return list(csv.reader(f))


def interval(num, den, n=40000):
    num, den = np.array(num, float), np.array(den, float)
    weights = rng.multinomial(len(num), np.full(len(num), 1 / len(num)), n)
    return np.quantile((weights @ num) / (weights @ den), [0.025, 0.975])


def exact(k, n):
    ci = binomtest(k, n).proportion_ci(0.95, "exact")
    return [ci.low, ci.high]


# Pgu-Face
report, table = json.loads((RESULTS / "pguface.json").read_text()), load(RESULTS / "pguface_per_photo.csv")[1:]
right, chosen = defaultdict(dict), defaultdict(dict)
for photo, condition, model, person, flag in table:
    owner = photo.split("_")[0]
    right[condition, model][owner] = person == owner
    chosen[condition, photo][model] = person
    same("flag " + photo + model, person == owner, int(flag))
listed, ps = GAP.read_text().split(), {}
for condition in ("session2_bare", "session2_sunglasses", "session1_sunglasses"):
    r, entry = {m: right[condition, m] for m in "ABC"}, report[condition]
    people = sorted(r["A"])
    same(condition + " people", len(people), report["people"])
    for m in "ABC":
        k = sum(r[m].values())
        same(f"{condition} {m} correct", k, entry["models"][m]["correct"])
        same(f"{condition} {m} exact", exact(k, len(people)), entry["models"][m]["exact_binomial_95"], 1e-6)
        same(f"{condition} {m} bootstrap", interval([r[m][p] for p in people], [1] * len(people)), entry["models"][m]["bootstrap_95"], 0.007)
        if condition != "session1_sunglasses":
            same(f"{condition} {m} longer gap", sum(r[m][p] for p in listed), report["longer_gap"][condition][m]["correct"])
    a, b = r["A"], r["B"]
    cells = [sum(a[p] and b[p] for p in people), sum(a[p] and not b[p] for p in people), sum(b[p] and not a[p] for p in people), sum(not a[p] and not b[p] for p in people)]
    same(condition + " four counts", cells, [entry["counts_A_and_B"][n] for n in ("both right", "only A right", "only B right", "both wrong")])
    same(condition + " difference", interval([int(b[p]) - int(a[p]) for p in people], [1] * len(people)), entry["differences"]["B minus A"]["bootstrap_95"], 0.007)
    if condition != "session1_sunglasses":
        ps[condition] = binomtest(cells[1], cells[1] + cells[2]).pvalue if cells[1] + cells[2] else 1.0
        same(condition + " p", ps[condition], entry["main_test"]["exact_mcnemar_p"], 1e-9)
low, high = sorted(ps, key=ps.get)
adjusted = {low: min(1, 2 * ps[low])}
adjusted[high] = max(adjusted[low], ps[high])
for condition, p in adjusted.items():
    same(condition + " Holm", p, report[condition]["main_test"]["holm_adjusted_p"], 1e-9)
    ends = report[condition]["differences"]["B minus A"]["bootstrap_95"]
    same(condition + " claim", p < 0.05 and (ends[0] > 1e-9 or ends[1] < -1e-9), report[condition]["main_test"]["difference_claimed"])
wrong = sorted((ph, c, v["A"]) for (c, ph), v in chosen.items() if v["A"] and v["A"] != ph.split("_")[0] and v["A"] == v["B"] == v["C"])
same("same wrong person", wrong == sorted((x["photo"], x["condition"], x["all_models_chose"]) for x in report["same_wrong_person_in_all_models"]), 1)

# ChokePoint
report, table = json.loads((RESULTS / "chokepoint.json").read_text()), load(RESULTS / "chokepoint_per_passage.csv")[1:]
session = lambda key: re.fullmatch(r".*@(P[12][EL]_S\d_C\d)\.\d", key).group(1)


def scores(m, name):
    rows = load(RUNS[m] / "chokepoint" / name)
    return rows[0][1:], {r[0]: np.array(r[1:], float) for r in rows[1:]}


RUNS = {m: next(d for d in (RUNS / m, *RUNS.glob(f"{m}_*")) if d.is_dir()) for m in "ABC"} if len(sys.argv) < 6 else {m: RUNS / f"{m}_{sys.argv[5]}" for m in "ABC"}
missed_by, present_by, total_by = {}, {}, {}
for m in "ABC":
    entry, mine = report["models"][m], [r for r in table if r[1] == m]
    t, main = entry["threshold"], entry["portal 2, all cameras"]
    names, first = scores(m, "portal1.csv")
    # The threshold: try every score, from the lowest, with plain loops.
    def false_marks(limit):
        out, marks = 0, set()
        for key, s in first.items():
            who = names.index(key.split("@")[0])
            others = np.delete(s, who)
            out += others.max() > limit
            if s.argmax() != who and s.max() > limit:
                marks.add((session(key), int(s.argmax())))
        return out, len(marks)
    n1, cells1 = len(first), len({session(k) for k in first}) * len(names)
    allowed = lambda limit: (lambda f: f[0] <= 0.01 * n1 and f[1] <= 0.01 * cells1)(false_marks(limit))
    every = sorted({float(v) for s in first.values() for v in s})
    lo, hi = 0, len(every) - 1  # Both counts fall as the limit rises, so a search by halves finds the first allowed score.
    while lo < hi:
        mid = (lo + hi) // 2
        lo, hi = (lo, mid) if allowed(every[mid]) else (mid + 1, hi)
    same(f"{m} threshold", every[lo], t)
    # Portal 2, from the per-passage table
    miss, total, marks, unknown, close = defaultdict(int), defaultdict(int), set(), defaultdict(list), defaultdict(int)
    sessions = {session(r[0]) for r in mine}
    for key, _, enrolled, person, similarity, accepted in mine:
        owner, yes = key.split("@")[0], person != "" and float(similarity) > t - 5e-7 and accepted == "True"
        if enrolled == "True":
            total[owner] += 1
            miss[owner] += not (yes and person == owner)
            close[owner] += person == owner
        else:
            unknown[owner].append(yes)
        if yes and person != owner:
            marks.add((session(key), person))
    people = sorted(total)
    present = [sum(q == p for _, q in marks) for p in people]
    missed_by[m], present_by[m], total_by[m] = [miss[p] for p in people], present, [total[p] for p in people]
    same(f"{m} missed", [sum(miss.values()), sum(total.values())], [main["missed"]["count"], main["missed"]["of"]])
    same(f"{m} falsely present", [len(marks), len(sessions) * len(people)], [main["falsely_present"]["count"], main["falsely_present"]["of"]])
    same(f"{m} closest", sum(close.values()), main["right_person_is_closest"]["count"])
    same(f"{m} unknown", [sum(map(sum, unknown.values())), sum(map(len, unknown.values()))], [main["unknown_accepted"]["count"], main["unknown_accepted"]["of"]])
    names, second = scores(m, "portal2.csv")
    left = sum(np.delete(s, names.index(k.split("@")[0])).max() > t for k, s in second.items() if k.split("@")[0] in names)
    same(f"{m} left out", left, main["left_out"]["count"])
    boot = {"missed": interval(missed_by[m], total_by[m]), "falsely_present": interval(present, [len(sessions)] * len(people))}
    for kind, target in (("missed", 0.05), ("falsely_present", 0.01)):
        same(f"{m} {kind} interval", boot[kind], main[kind]["bootstrap_95"], 0.007)
        same(f"{m} {kind} verdict", main[kind]["bootstrap_95"][0] > target + 1e-9, entry["verdicts"][kind]["verdict"] == "not met")
        same(f"{m} {kind} observed", main[kind]["count"] / main[kind]["of"] > target + 1e-9, entry["verdicts"][kind]["observed_rate_is_above_target"])
    # Single frames by eye distance
    names, frames = scores(m, "frames.csv")
    groups, bounds = defaultdict(lambda: [0, 0, 0]), [(0, 20, "below 20"), (20, 30, "20 to 30"), (30, 40, "30 to 40"), (40, 60, "40 to 60"), (60, 1e9, "60 and more")]
    for file in LABELS.glob("P2*.xml"):
        for number, body in re.findall(r'<frame number="(\d+)"\s*>(.*?)</frame>', file.read_text(), re.S):
            who, eyes = re.search(r'person id="(\d+)"', body), re.findall(r'Eye x="(\d+)" y="(\d+)"', body)
            if who and len(eyes) == 2 and who.group(1) in names:
                (x0, y0), (x1, y1) = np.array(eyes, float)
                name = next(n for a, b, n in bounds if a <= np.hypot(x0 - x1, y0 - y1) < b)
                s = frames.get(f"{file.stem}/{number}")
                groups[name][0] += 1
                groups[name][1] += s is None
                groups[name][2] += s is not None and names[int(s.argmax())] == who.group(1)
    for name, (n, none, good) in groups.items():
        e = entry["single_frames_by_eye_distance"][name]
        same(f"{m} frames {name}", [n, none, good / n], [e["frames"], e["frames_without_a_usable_face"], e["right_person_is_closest"]])
    same(f"{m} groups", len(groups), len(entry["single_frames_by_eye_distance"]))
main = report["main_comparison_of_A_and_B"]
for kind, by in (("missed", missed_by), ("falsely_present", present_by)):
    d, of = np.subtract(by["B"], by["A"]), total_by["A"] if kind == "missed" else [len(sessions)] * len(by["A"])
    same("main " + kind, d.sum() / sum(of), main[kind]["difference"])
    same("main interval " + kind, interval(d, of), main[kind]["bootstrap_95"], 0.007)
low, high = main["missed"]["bootstrap_95"]
same("main claim", low > 1e-9 or high < -1e-9, main["difference_claimed"])

# Model C on the student photos
path = RESULTS / "students_model_c.json"
if path.exists():
    report = json.loads(path.read_text())
    for name, version, label in (("students", "", "original"), ("students_v2", "_v2", "corrected")):
        rows = load(RUNS["C"].parent.parent / "public_students/C" / f"{name}.csv")
        good = {r[0] for r in rows[1:] if rows[0][1:][int(np.argmax(np.array(r[1:], float)))] == r[0][:3]}
        table = load(Path(__file__).resolve().parents[1] / f"results/per_photo{version}.csv")
        head = table[0]
        for m in "AB":
            k = sum(r[head.index(f"{m}_no_training")] == r[head.index("student_id")] for r in table[1:])
            same(f"students {label} {m}", k, report[label][m]["correct"])
        print(f"students {label}: C chose the right student in {len(good)} photos; script {report[label]['C']['correct']} (photos with a wrongly chosen face are errors)")
print(f"{checked - len(problems)} of {checked} comparisons agree")
print("\n".join(problems))
sys.exit(bool(problems))
