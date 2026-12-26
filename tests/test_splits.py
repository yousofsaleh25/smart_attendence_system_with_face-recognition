"""Tests for the cross-validation splits: first on invented data, then on the real file if it exists.

Each rule is also tested on splits broken on purpose, to show that the checker notices.
"""

import copy
import csv
import re
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts")]
from attendance.splits import FOLDS, assign_folds, find_problems, group_duplicates, inner_splits
from make_splits import SEED, build, correct, decide, read_answers

SPLITS, STATUS = ROOT / "splits/photos_v1.csv", ROOT / "splits/photo_status_v1.csv"
COUNTS = [5] * 15 + [4] * 8 + [3] * 2


def invented():
    """The same photo counts as our data, with some duplicates, one failed detection and one exclusion."""
    status = {f"S{s:02d}_P{p}": "ok" for s, n in enumerate(COUNTS, 1) for p in range(1, n + 1)}
    status |= {"S02_P1": "no_face", "S03_P2": "wrong_face", "S04_P5": "excluded_wrong_student"}
    duplicates = [("S01_P1", "S01_P2"), ("S01_P2", "S01_P3"), ("S16_P1", "S16_P4"), ("S24_P1", "S24_P2")]
    return status, duplicates


class BuildTest(unittest.TestCase):
    def setUp(self):
        self.status, self.duplicates = invented()
        self.rows = build(self.status, self.duplicates)
        self.expected = {p for p, s in self.status.items() if not s.startswith("excluded")}
        self.detected = {p for p, s in self.status.items() if s == "ok"}
        self.fold = {r["photo_id"]: r["fold"] for r in self.rows}

    def problems(self, rows):
        return " | ".join(find_problems(rows, self.expected, self.detected))

    def test_good_splits_pass(self):
        self.assertEqual(self.problems(self.rows), "")
        self.assertEqual(len(self.rows), 112)
        self.assertEqual(self.fold["S01_P1"], self.fold["S01_P3"])  # Linked only through P2.

    def test_fold_sizes_are_close(self):
        sizes = [list(self.fold.values()).count(f) for f in range(1, FOLDS + 1)]
        self.assertLessEqual(max(sizes) - min(sizes), 2, sizes)
        singles = assign_folds({p: f"{p[:3]}_G{p[-1]}" for p in invented()[0]}, SEED)
        sizes = [sum(r["fold"] == f for r in singles) for f in range(1, FOLDS + 1)]
        self.assertEqual(sorted(sizes), [22, 22, 23, 23, 23])

    def test_same_seed_gives_the_same_splits_whatever_the_input_order(self):
        shuffled = dict(reversed(self.status.items()))
        self.assertEqual(build(shuffled, self.duplicates[::-1]), self.rows)
        self.assertNotEqual(assign_folds(group_duplicates({p: p[:3] for p in self.expected}, []), SEED + 1),
                            assign_folds(group_duplicates({p: p[:3] for p in self.expected}, []), SEED))

    def test_a_student_keeps_a_training_photo_in_every_inner_split(self):
        # S24 has three photos in two groups. When one group is tested, the other must stay in training.
        for test_fold in {self.fold["S24_P1"], self.fold["S24_P3"]}:
            for _, train, held in inner_splits(self.rows, test_fold, self.detected):
                self.assertTrue(any(p.startswith("S24") for p in train))
                self.assertFalse(any(p.startswith("S24") for p in held))

    def test_checker_notices_broken_splits(self):
        def broken(change):
            rows = copy.deepcopy(self.rows)
            change(rows, {r["photo_id"]: r for r in rows})
            return self.problems(rows)

        def other(fold):
            return fold % FOLDS + 1

        cases = {
            "tested 0 times": lambda rows, by: rows.remove(by["S05_P1"]),
            "tested 2 times": lambda rows, by: rows.append(dict(by["S05_P1"])),
            "not a usable photo": lambda rows, by: rows.append(dict(by["S04_P1"], photo_id="S04_P5")),
            "wrong student ID": lambda rows, by: by["S05_P1"].update(student_id="S06"),
            "is in 2 folds": lambda rows, by: by["S01_P1"].update(fold=other(by["S01_P1"]["fold"])),
            "a duplicate group is in both parts": lambda rows, by: by["S01_P1"].update(fold=other(by["S01_P1"]["fold"])),
            "2 groups in fold": lambda rows, by: by["S05_P1"].update(fold=by["S05_P2"]["fold"]),
            "has no photo to train on": lambda rows, by: [r.update(fold=1) for r in rows if r["student_id"] == "S25"],
        }
        for message, change in cases.items():
            with self.subTest(message):
                self.assertIn(message, broken(change))

    def test_failed_detections_do_not_count_as_training_photos(self):
        for photo in ("S25_P1", "S25_P2"):
            self.status[photo] = "no_face"
        with self.assertRaisesRegex(ValueError, "S25 has no photo to train on"):
            build(self.status, self.duplicates)

    def test_stops_when_a_student_has_too_little(self):
        with self.assertRaisesRegex(ValueError, "S25 has 2 usable photos"):
            build(self.status | {"S25_P1": "excluded_wrong_student"}, self.duplicates)
        with self.assertRaisesRegex(ValueError, "S25 has 3 usable photos in 1 groups"):
            build(self.status, [("S25_P1", "S25_P2"), ("S25_P2", "S25_P3")])

    def test_same_shot_across_students_needs_an_exclusion(self):
        with self.assertRaisesRegex(ValueError, "different students"):
            build(self.status, [("S05_P1", "S06_P1")])
        build(self.status, [("S04_P5", "S06_P1")])  # S04_P5 is excluded.


class AnswersTest(unittest.TestCase):
    PAGE = {"page_id": "abc", "pairs": [["S01_P1", "S02_P1"], ["S01_P1", "S01_P2"]],
            "students": [{"id": "S01", "photos": [{"id": "S01_P1", "faces": 1}, {"id": "S01_P2", "faces": 0}]},
                         {"id": "S02", "photos": [{"id": "S02_P1", "faces": 2}]}]}
    LINES = """page,abc,page_id,abc
        pair,S01_P1|S02_P1,duplicate,no
        pair,S01_P1|S01_P2,duplicate,yes
        photo,S01_P1,wrong_face,no
        photo,S01_P1,wrong_student,no
        photo,S01_P2,wrong_student,no
        photo,S02_P1,wrong_face,yes
        photo,S02_P1,wrong_student,no
        within,S01_P1|S01_P2,duplicate,yes
        student,S01,occasions,one
        student,S01,checked,yes
        student,S02,occasions,unclear
        student,S02,checked,yes"""

    def run_with(self, old="", new=""):
        lines = self.LINES.replace(old, new) if old else self.LINES
        rows = [dict(zip(("type", "item", "question", "answer"), line.strip().split(","))) for line in lines.splitlines()]
        return decide(read_answers(rows, self.PAGE), self.PAGE)

    def test_answers_become_decisions(self):
        status, duplicates = self.run_with()
        self.assertEqual(status, {"S01_P1": "ok", "S01_P2": "no_face", "S02_P1": "wrong_face"})
        self.assertEqual(duplicates, [("S01_P1", "S01_P2")])

    def test_a_correction_changes_every_copy_of_the_answer(self):
        rows = [dict(zip(("type", "item", "question", "answer"), line.strip().split(","))) for line in self.LINES.splitlines()]
        answers = read_answers(rows, self.PAGE)
        change = {"photo_a": "S01_P2", "photo_b": "S01_P1", "same_shot": "no"}
        self.assertEqual(decide(correct(answers, [change]), self.PAGE)[1], [])
        for bad in ({"photo_a": "S09_P1"}, {"same_shot": "maybe"}):
            with self.assertRaisesRegex(ValueError, "a correction names an unknown pair"):
                correct(answers, [change | bad])

    def test_incomplete_or_conflicting_answers_stop(self):
        for old, new, message in (("P2,duplicate,yes\n        photo", "P2,duplicate,unanswered\n        photo", "missing"),
                                  ("S01,checked,yes", "S01,checked,unanswered", "missing"),
                                  ("within,S01_P1|S01_P2,duplicate,yes", "within,S01_P1|S01_P2,duplicate,no", "both yes and no"),
                                  ("page_id,abc", "page_id,xyz", "different version")):
            with self.subTest(message), self.assertRaisesRegex(ValueError, message):
                self.run_with(old, new)


@unittest.skipUnless(SPLITS.exists(), "splits/photos_v1.csv does not exist yet")
class RealSplitsTest(unittest.TestCase):
    def test_real_file(self):
        rows = list(csv.DictReader(SPLITS.open(encoding="utf-8")))
        status = {r["photo_id"]: r["status"] for r in csv.DictReader(STATUS.open(encoding="utf-8"))}
        self.assertEqual(len(status), sum(COUNTS))
        expected = {p for p, s in status.items() if not s.startswith("excluded")}
        self.assertEqual(find_problems(rows, expected, {p for p, s in status.items() if s == "ok"}), [])

    def test_only_ids_are_published(self):
        allowed = r"(S\d\d_P\d,S\d\d,S\d\d_G\d,[1-5]|S\d\d_P\d,(ok|no_face|wrong_face|excluded_wrong_student|excluded_corrupt))"
        for path in (SPLITS, STATUS):
            for line in path.read_text("utf-8").splitlines()[1:]:
                self.assertRegex(line, re.compile(allowed + r"\Z"))


if __name__ == "__main__":
    unittest.main()
