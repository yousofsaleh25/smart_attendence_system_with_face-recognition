"""Tests of scripts/sensitivity_chokepoint.py on invented scores. The expected numbers were worked out by hand. No saved score is read."""

import json
import sys
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts")]
import sensitivity_chokepoint as s

N = float("nan")
NAMES = ["0012", "0026", "0030"]
# Portal 1: 0012 and 0026 look alike (0.8 and 0.7). 0030 is only like 0012, with 0.3.
FIRST = (np.array([[0.95, 0.8, 0.1], [0.7, 0.9, 0.2], [0.3, 0.1, 0.9]]), np.array([0, 1, 2]), np.array([0, 0, 0]))
# Portal 2: one passage each, one more of 0030 without a face, and one unknown person who is a little like 0030.
SECOND = (np.array([[0.75, 0.6, 0.0], [0.85, 0.9, 0.0], [0.2, 0.1, 0.5], [N, N, N], [0.1, 0.2, 0.25]]), np.array([0, 1, 2, 2, -1]), np.array([0, 0, 0, 1, 1]))
KEYS = ["a", "b", "c", "d", "e"]
SAVED = {m: {"1": FIRST, "2": SECOND} for m in "ABC"}


class RemoveTest(unittest.TestCase):
    def numbers(self, removed):
        e = s.remove(SAVED, NAMES, removed, True)["models"]["A"]
        return e["threshold"], e["threshold_set_by"], [(e[k]["count"], e[k]["of"]) for k in ("missed", "falsely_present", "left_out", "unknown_accepted")]

    def test_nobody(self):
        """Threshold 0.8: 0.75 and 0.5 are missed, and the passage without a face. Left out, 0026 still marks 0012 with 0.85."""
        self.assertEqual(self.numbers(()), (0.8, ["0012 as 0026"], [(3, 4), (0, 6), (1, 4), (0, 1)]))

    def test_without_one_of_the_pair(self):
        """Without 0026 the highest left-out score at portal 1 is 0.3 (0030 as 0012)."""
        self.assertEqual(self.numbers(("0026",)), (0.3, ["0030 as 0012"], [(1, 3), (0, 4), (0, 3), (0, 1)]))

    def test_without_the_pair(self):
        """One person is left, so there is nobody else to mark. The threshold falls to -1, and the unknown person marks 0030."""
        threshold, _, counts = self.numbers(("0012", "0026"))
        self.assertEqual((threshold, counts), (-1.0, [(1, 2), (1, 2), (0, 2), (1, 1)]))

    def test_the_saved_scores_are_not_changed(self):
        before = SECOND[0].copy()
        s.remove(SAVED, NAMES, ("0012",), True)
        np.testing.assert_array_equal(before, SECOND[0])

    def test_difference_is_b_minus_a(self):
        better = (np.where(np.isnan(SECOND[0]), N, SECOND[0]) + np.array([[0.2, 0, 0], [0, 0, 0], [0, 0, 0.4], [0, 0, 0], [0, 0, 0]]), *SECOND[1:])
        report = s.remove({**SAVED, "B": {"1": FIRST, "2": better}}, NAMES, (), True)
        self.assertEqual(report["missed_B_minus_A"]["difference"], -0.5)  # Two of four fewer


class ThresholdsTest(unittest.TestCase):
    def test_every_step(self):
        result = s.all_thresholds(SECOND, NAMES, KEYS)
        # Own scores 0.75, 0.9, 0.5 and no face; left out 0.6, 0.85, 0.2 and no face; unknown 0.25.
        self.assertEqual(result["rows"], [[-1.0, 1, 3, 1], [0.2, 1, 2, 1], [0.25, 1, 2, 0], [0.5, 2, 2, 0], [0.6, 2, 1, 0], [0.75, 3, 1, 0], [0.85, 3, 0, 0], [0.9, 4, 0, 0]])
        self.assertEqual(result["lowest_similarity_of_an_enrolled_person_to_themselves"], {"similarity": 0.5, "passage": "c"})
        self.assertEqual(result["highest_similarity_of_an_unknown_person_to_anyone"], {"similarity": 0.25, "passage": "e", "closest_person": "0030"})
        self.assertEqual(result["highest_similarity_of_a_left_out_person_to_anyone_else"], {"similarity": 0.85, "passage": "b", "closest_person": "0012"})
        self.assertEqual((result["fewest_missed_with_no_left_out_passage_accepted"], result["fewest_missed_with_no_unknown_passage_accepted"]), (3, 1))

    def test_it_counts_like_the_official_code(self):
        rng = np.random.default_rng(3)
        walkers = np.array([*np.repeat(np.arange(6), 10), *[-1] * 15])
        scores = rng.uniform(-0.2, 0.6, (75, 6)).round(2)  # Rounded, so that ties happen
        scores[np.arange(60), walkers[:60]] += 0.2
        data = (scores, walkers, np.tile(np.arange(5), 15))
        for t, missed, left, unknown in s.all_thresholds(data, list("abcdef"), [str(i) for i in range(75)])["rows"]:
            errors = s.count(*data, 6, t)
            self.assertEqual((sum(errors["missed"]), sum(errors["left_out"]), sum(errors["unknown"])), (missed, left, unknown))


class ReportTest(unittest.TestCase):
    def test_all_cases_and_readable_json(self):
        report = s.analyse(SAVED, NAMES, KEYS)
        self.assertEqual(set(report["each_other_person_removed"]), {"lowest_and_highest_rate", "0030"})
        self.assertEqual(json.loads(s.as_text(report)), json.loads(json.dumps(report)))

    def test_other_numbers_than_the_official_ones_stop_the_script(self):
        nobody = s.analyse(SAVED, NAMES, KEYS)["people_removed"]["nobody (the official result)"]
        official = {"models": {m: {"threshold": e["threshold"], "portal 2, all cameras": e} for m, e in nobody["models"].items()}, "differences": {"B minus A": {"missed": nobody["missed_B_minus_A"]}}}
        self.assertTrue(s.agrees(official, nobody))
        changed = json.loads(json.dumps(official))
        changed["models"]["C"]["portal 2, all cameras"]["left_out"]["count"] += 1
        self.assertFalse(s.agrees(changed, nobody))
        with mock.patch.object(s, "read_saved", lambda: (SAVED, NAMES, KEYS)), mock.patch.object(s, "write_whole") as write, self.assertRaisesRegex(ValueError, "not the official"):
            s.main()  # The invented scores do not give the official numbers.
        write.assert_not_called()


if __name__ == "__main__":
    unittest.main()
