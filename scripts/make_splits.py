"""Turn the user's review answers into the final list of usable photos and their folds.

Reads private/review/answers.csv and, if it exists, corrections.csv beside it, which holds later answers about
single pairs (photo_a, photo_b, same_shot, source) and wins over answers.csv. Writes splits/photos_v1.csv (one row per usable photo) and
splits/photo_status_v1.csv (all photos, with the reason for each exclusion or detection failure).
Stops without writing anything if an answer is missing or a rule cannot be met.
"""

import csv
import json
import re
import sys
from collections import Counter
from itertools import combinations
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from attendance.photos import PRIVATE, ROOT, load_photo_map, read_csv, run_safely
from attendance.splits import FOLDS, assign_folds, find_problems, group_duplicates

SEED = 42


def read_answers(rows, page):
    """Check that the answers are complete and belong to this page. Return {(type, item, question): answer}."""
    answers = {(r["type"], r["item"], r["question"]): r["answer"] for r in rows}
    if answers.get(("page", page["page_id"], "page_id")) != page["page_id"]:
        raise ValueError("the answers belong to a different version of the review page")
    needed = {("pair", f"{a}|{b}", "duplicate"): {"yes", "no"} for a, b in page["pairs"]}
    for student in page["students"]:
        photos = student["photos"]
        needed |= {("photo", p["id"], "wrong_student"): {"yes", "no"} for p in photos}
        needed |= {("photo", p["id"], "wrong_face"): {"yes", "no"} for p in photos if p["faces"]}
        needed |= {("within", f"{a['id']}|{b['id']}", "duplicate"): {"yes", "no"} for a, b in combinations(photos, 2)}
        needed["student", student["id"], "occasions"] = {"one", "several", "unclear"}
        needed["student", student["id"], "checked"] = {"yes"}
    missing = [key for key, allowed in needed.items() if answers.get(key) not in allowed]
    if missing:
        raise ValueError(f"{len(missing)} answers are missing, the first is {' '.join(missing[0])}")
    return {key: answers[key] for key in needed}


def decide(answers, page):
    """Return (status of every photo, duplicate pairs). A pair judged twice with different answers is an error."""
    status = {}
    for student in page["students"]:
        for photo in student["photos"]:
            wrong_face = answers.get(("photo", photo["id"], "wrong_face")) == "yes"
            status[photo["id"]] = ("excluded_wrong_student" if answers["photo", photo["id"], "wrong_student"] == "yes"
                                   else "no_face" if not photo["faces"] else "wrong_face" if wrong_face else "ok")
    judged = {}
    for (kind, item, _), answer in answers.items():
        if kind in ("pair", "within"):
            pair = tuple(sorted(item.split("|")))
            if judged.setdefault(pair, answer) != answer:
                raise ValueError(f"{pair[0]} and {pair[1]} were answered both yes and no")
    return status, sorted(pair for pair, answer in judged.items() if answer == "yes")


def correct(answers, corrections):
    """Apply later answers about single pairs to every place where the pair was asked."""
    answers = dict(answers)
    for row in corrections:
        pair = {row["photo_a"], row["photo_b"]}
        keys = [k for k in answers if k[0] in ("pair", "within") and set(k[1].split("|")) == pair]
        if not keys or row["same_shot"] not in ("yes", "no"):
            raise ValueError("a correction names an unknown pair or has no yes or no answer")
        answers.update(dict.fromkeys(keys, row["same_shot"]))
    return answers


def build(status, duplicates):
    """Return the rows of the split file, or stop if a student has too few photos."""
    students = {photo: photo.split("_")[0] for photo in status}
    excluded = {photo for photo, value in status.items() if value.startswith("excluded")}
    groups = group_duplicates(students, duplicates, excluded)
    for student in sorted(set(students.values())):
        photos = [p for p in groups if students[p] == student]
        if len(photos) < 3 or len({groups[p] for p in photos}) < 2:
            raise ValueError(f"{student} has {len(photos)} usable photos in {len({groups[p] for p in photos})} "
                             "groups, but needs at least 3 photos in 2 groups")
    rows = assign_folds(groups, SEED)
    problems = find_problems(rows, set(groups), {p for p, value in status.items() if value == "ok"})
    if problems:
        raise ValueError("; ".join(problems))
    return rows


def write_public(path, rows):
    path.parent.mkdir(exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def main():
    html = (PRIVATE / "review/index.html").read_text("utf-8")
    page = json.loads(re.search(r"const DATA = (.*);\n", html).group(1))
    path = PRIVATE / "review/answers.csv"
    if not path.exists():
        raise ValueError("private/review/answers.csv does not exist yet")
    answers = read_answers(read_csv(path), page)
    corrections = PRIVATE / "review/corrections.csv"
    if corrections.exists():
        answers = correct(answers, read_csv(corrections))
    status, duplicates = decide(answers, page)
    if set(status) != {p["photo_id"] for p in load_photo_map()}:
        raise ValueError("the review page does not cover every photo")
    rows = build(status, duplicates)
    write_public(ROOT / "splits/photos_v1.csv", rows)
    write_public(ROOT / "splits/photo_status_v1.csv", [{"photo_id": p, "status": s} for p, s in sorted(status.items())])
    print("status:", dict(Counter(status.values())))
    print("duplicate pairs:", len(duplicates), " groups:", len({r["duplicate_group"] for r in rows}))
    print("fold sizes:", [sum(r["fold"] == f for r in rows) for f in range(1, FOLDS + 1)])
    print("occasions:", dict(Counter(v for (k, _, q), v in answers.items() if q == "occasions")))
    return 0


if __name__ == "__main__":
    sys.exit(run_safely(main))
