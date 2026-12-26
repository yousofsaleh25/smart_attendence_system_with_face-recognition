"""Recalculate results/comparison.json from per_photo.csv alone, and check the published files. Does not use compare.py.

    python tests/check_results.py        the original result
    python tests/check_results.py v2     the corrected result
"""

import csv
import hashlib
import json
import os
import re
import sys
from collections import Counter
from math import comb
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
WORK = Path(os.environ.get("ATTENDANCE_WORK", "D:/attendance_work"))
MODES, SEEDS = ("frozen", "fine_tuned"), range(42, 47)


def read(path):
    with open(path, newline="", encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


V = "_v2" if "v2" in sys.argv[1:] else ""
report = json.loads((ROOT / f"results/comparison{V}.json").read_text("utf-8"))
photos, people = read(ROOT / f"results/per_photo{V}.csv"), read(ROOT / f"results/per_student{V}.csv")
ids = [r["student_id"] for r in people]
draws = np.random.default_rng(42).integers(0, len(ids), (10_000, len(ids)))
problems, checked = [], 0


def same(what, ours, theirs):
    global checked
    checked += 1
    if not np.allclose(ours, theirs, rtol=0, atol=1e-9):
        problems.append(f"{what}: {ours} against {theirs}")


def interval(values, rows):
    """Bootstrap over students of sum(values) / number of photos."""
    top, bottom = np.zeros(len(ids)), np.zeros(len(ids))
    for value, r in zip(values, rows):
        top[ids.index(r["student_id"])] += value
        bottom[ids.index(r["student_id"])] += 1
    return np.quantile(top[draws].sum(1) / bottom[draws].sum(1), [0.025, 0.975])


def right(column, rows):
    return [int(r[column] == r["student_id"]) for r in rows]


def check(what, column, entry, rows, full=True):
    ok = right(column, rows)
    same(f"{what} correct", [sum(ok), len(ok), sum(ok) / len(ok)], [entry["correct"], entry["photos"], entry["accuracy"]])
    same(f"{what} bootstrap", interval(ok, rows), entry["bootstrap_95"])
    low, high = entry["exact_binomial_95"]  # Each end must leave a tail of 2.5%.
    tail = lambda p, ks: sum(comb(len(ok), k) * p**k * (1 - p) ** (len(ok) - k) for k in ks)
    same(f"{what} binomial", [tail(low, range(sum(ok), len(ok) + 1)) if sum(ok) else 0.025, tail(high, range(sum(ok) + 1)) if sum(ok) < len(ok) else 0.025], [0.025, 0.025])
    if full:
        named, true = Counter(r[column] for r in rows), Counter(r["student_id"] for r in rows)
        hits = Counter(r["student_id"] for r, o in zip(rows, ok) if o)
        same(f"{what} macro-F1", np.mean([2 * hits[s] / (named[s] + true[s]) for s in ids]), entry["macro_f1"])
        seen = [o for o, r in zip(ok, rows) if r["face_detected"] == "yes"]
        same(f"{what} detected", sum(seen) / len(seen), entry["accuracy_on_detected_faces"])


def difference(what, a, b, entry, rows):
    values = [y - x for x, y in zip(right(a, rows), right(b, rows))]
    same(f"{what} difference", sum(values) / len(values), entry["difference_B_minus_A"])
    same(f"{what} difference interval", interval(values, rows), entry["bootstrap_95"])


# The mode chosen for each fold must explain the column of the main comparison.
for m in "AB":
    for r in photos:
        mode = report["chosen_settings"][m][f"test fold {r['fold']}"]["mode"]
        for s in SEEDS:
            checked += 1
            if r[f"{m}_chosen_seed{s}"] != r[f"{m}_{mode}_seed{s}"]:
                problems.append(f"{m} seed {s}: {r['photo_id']} does not come from the chosen mode")

main, more = report["main_comparison"], report["descriptive_without_tests"]
for m in "AB":
    check(f"{m} main", f"{m}_chosen_seed42", main[m], photos)
    check(f"{m} no training", f"{m}_no_training", more["no_training"][m], photos)
    for mode in MODES:
        check(f"{m} {mode}", f"{m}_{mode}_seed42", more["model_and_mode"][f"{m} {mode}"], photos)
    for mode in ("chosen", *MODES):
        for s in SEEDS:
            check(f"{m} {mode} {s}", f"{m}_{mode}_seed{s}", more["all_seeds"][f"{m} {mode}"][str(s)], photos)
difference("main", "A_chosen_seed42", "B_chosen_seed42", main, photos)
difference("no training", "A_no_training", "B_no_training", more["no_training"]["B minus A"], photos)
for size in (64, 32, 24, 16):
    kept, entry = [r for r in photos if r[f"A_face{size}px"]], more["smaller_faces"][f"{size} pixels"]
    same(f"{size} photos", len(kept), entry["photos"])
    for when, column in (("shrunken", f"face{size}px"), ("same photos before shrinking", "chosen_seed42")):
        for m in "AB":
            check(f"{size} {when} {m}", f"{m}_{column}", entry[when][m], kept, full=False)
        difference(f"{size} {when}", f"A_{column}", f"B_{column}", entry[when]["B minus A"], kept)

pairs = Counter(zip(right("A_chosen_seed42", photos), right("B_chosen_seed42", photos)))
same("four counts", [pairs[1, 1], pairs[1, 0], pairs[0, 1], pairs[0, 0]], [main["counts"][k] for k in ("both right", "only A right", "only B right", "both wrong")])
few, n = min(pairs[1, 0], pairs[0, 1]), pairs[1, 0] + pairs[0, 1]
same("McNemar", min(1, sum(comb(n, k) for k in range(few + 1)) / 2 ** (n - 1)) if n else 1, main["exact_mcnemar_p"])

for column in [c for c in people[0] if c[:2] in ("A_", "B_")]:
    name = column.removesuffix("_photos")
    for row in people:
        mine = [r for r in photos if r["student_id"] == row["student_id"]]
        same(f"{column} {row['student_id']}", int(row[column]), sum(bool(r[name]) for r in mine) if column.endswith("_photos") else sum(right(name, mine)))

splits = {(r["photo_id"], r["student_id"], r["fold"]) for r in read(ROOT / "splits/photos_v1.csv")}
if {(r["photo_id"], r["student_id"], r["fold"]) for r in photos} != splits or len(photos) != 113:
    problems.append("the photos differ from the splits")
matched = 0
for model in ("senet50", "lvface_b"):
    for name, digest in json.loads((ROOT / f"results/predictions{V}_{model}.json").read_text("utf-8"))["sha256"].items():
        matched += hashlib.sha256((WORK / f"runs/students{V}" / model / name).read_bytes()).hexdigest() == digest
if matched != 220:
    problems.append("a saved file differs from its SHA-256")
for name in (f"per_photo{V}.csv", f"per_student{V}.csv"):
    rows = list(csv.reader(open(ROOT / "results" / name, newline="", encoding="utf-8")))
    strange = [v for row in rows[1:] for v in row if not re.fullmatch(r"S\d\d(_P\d+)?|\d+|yes|no|", v)]
    if strange:
        problems.append(f"{name} has {len(strange)} values that are not IDs, numbers, yes or no")
print(f"{checked} comparisons, {matched} of 220 saved files match, {len(problems)} problems")
print("\n".join(problems[:20]))
sys.exit(1 if problems else 0)
