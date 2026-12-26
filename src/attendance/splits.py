"""Cross-validation folds that keep near-duplicate photos together, and a checker for them.

A row is a dict with photo_id, student_id, duplicate_group and fold. "Detected" photos are those with a
usable face. The others stay in the splits and count as errors when tested, but cannot be trained on.
"""

import random
from collections import Counter, defaultdict
from itertools import permutations

FOLDS = 5


def group_duplicates(students, duplicates, excluded=()):
    """Return {photo: group ID}. Photos linked by any chain of duplicates share a group.

    `students` maps each photo to its student. A duplicate pair across two students means that a photo is
    in the wrong folder, so it is an error unless one of the two photos has been excluded.
    """
    parent = {photo: photo for photo in students}

    def root(photo):
        while parent[photo] != photo:
            photo = parent[photo]
        return photo

    for a, b in duplicates:
        if students[a] == students[b]:
            parent[root(b)] = root(a)
        elif a not in excluded and b not in excluded:
            raise ValueError(f"{a} and {b} are marked as the same shot but belong to different students")
    members = defaultdict(list)
    for photo in sorted(students):
        if photo not in excluded:
            members[students[photo], root(photo)].append(photo)
    groups, count = {}, Counter()
    for (student, _), photos in sorted(members.items(), key=lambda item: item[1]):
        count[student] += 1
        groups.update(dict.fromkeys(photos, f"{student}_G{count[student]}"))
    return groups


def assign_folds(groups, seed):
    """Return rows with folds 1 to 5. A student's groups go to different folds, and fold sizes stay close."""
    by_student = defaultdict(lambda: defaultdict(list))
    for photo, group in groups.items():
        by_student[group.split("_")[0]][group].append(photo)
    generator = random.Random(seed)
    order = sorted(by_student)
    generator.shuffle(order)
    order.sort(key=lambda student: -len(by_student[student]))  # The least flexible students first.
    sizes, rows = [0] * FOLDS, []
    for student in order:
        members = [by_student[student][g] for g in sorted(by_student[student])]
        if len(members) > FOLDS:
            raise ValueError(f"{student} has more groups than there are folds")
        options = list(permutations(range(FOLDS), len(members)))
        generator.shuffle(options)
        cost = lambda option: sum((sizes[f] + len(m)) ** 2 - sizes[f] ** 2 for f, m in zip(option, members))
        for fold, photos in zip(min(options, key=cost), members):
            sizes[fold] += len(photos)
            rows += [{"photo_id": p, "student_id": student, "duplicate_group": groups[p], "fold": fold + 1}
                     for p in photos]
    return sorted(rows, key=lambda row: row["photo_id"])


def outer_split(rows, test_fold):
    """Return (training photo IDs, test photo IDs)."""
    return ([r["photo_id"] for r in rows if int(r["fold"]) != test_fold],
            [r["photo_id"] for r in rows if int(r["fold"]) == test_fold])


def inner_splits(rows, test_fold, detected):
    """Yield (validation fold, training IDs, validation IDs) for the four folds that are not tested.

    If validating on a student's photos would leave no detected photo of that student to train on, those
    photos stay in training and are not validated in that inner split.
    """
    pool = [r for r in rows if int(r["fold"]) != test_fold]
    for fold in range(1, FOLDS + 1):
        if fold == test_fold:
            continue
        trainable = {r["student_id"] for r in pool if int(r["fold"]) != fold and r["photo_id"] in detected}
        held = [r["photo_id"] for r in pool if int(r["fold"]) == fold and r["student_id"] in trainable]
        yield fold, [r["photo_id"] for r in pool if r["photo_id"] not in set(held)], held


def find_problems(rows, expected, detected):
    """Return a list of everything wrong with the splits. `expected` holds every photo that must be tested."""
    problems = []
    student = {r["photo_id"]: r["student_id"] for r in rows}
    group = {r["photo_id"]: r["duplicate_group"] for r in rows}
    students = {photo.split("_")[0] for photo in expected}

    tested = Counter(p for fold in range(1, FOLDS + 1) for p in outer_split(rows, fold)[1])
    problems += [f"{p} is tested {tested[p]} times" for p in sorted(expected) if tested[p] != 1]
    problems += [f"{p} is not a usable photo" for p in sorted(tested.keys() - set(expected))]
    problems += [f"{r['photo_id']} has the wrong student ID" for r in rows if r["photo_id"].split("_")[0] != r["student_id"]]

    folds = defaultdict(set)
    for r in rows:
        folds[r["duplicate_group"]].add(int(r["fold"]))
    problems += [f"{g} is in {len(f)} folds" for g, f in sorted(folds.items()) if len(f) > 1]
    seen = Counter((r["student_id"], fold) for r, fold in
                   {(r["duplicate_group"], int(r["fold"])): (r, int(r["fold"])) for r in rows}.values())
    problems += [f"{s} has {n} groups in fold {f}" for (s, f), n in sorted(seen.items()) if n > 1]

    def check(name, train, held):
        missing = students - {student[p] for p in train if p in detected}
        problems.extend(f"{name}: {s} has no photo to train on" for s in sorted(missing))
        if set(train) & set(held):
            problems.append(f"{name}: a photo is in both parts")
        if {group[p] for p in train} & {group[p] for p in held}:
            problems.append(f"{name}: a duplicate group is in both parts")

    for test_fold in range(1, FOLDS + 1):
        train, test = outer_split(rows, test_fold)
        check(f"test fold {test_fold}", train, test)
        for fold, inner_train, held in inner_splits(rows, test_fold, detected):
            check(f"test fold {test_fold}, validation fold {fold}", inner_train, held)
            if set(inner_train + held) & set(test):
                problems.append(f"test fold {test_fold}, validation fold {fold}: uses a test photo")
    return problems
