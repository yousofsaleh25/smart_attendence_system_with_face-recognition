"""Test that edited copies are ranked first, using drawn images and a public portrait."""

import sys
import unittest
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts")]
from attendance.photos import WORK
from find_duplicates import rank_pairs


class DuplicateTest(unittest.TestCase):
    def test_copies_come_before_every_other_pair(self):
        base = cv2.cvtColor(cv2.imread(str(WORK / "testdata/astronaut.png")), cv2.COLOR_BGR2RGB)
        jpeg = cv2.imdecode(cv2.imencode(".jpg", base, [cv2.IMWRITE_JPEG_QUALITY, 25])[1], cv2.IMREAD_COLOR)
        copies = {"resized": cv2.resize(base, (300, 300)), "recompressed": jpeg, "mirrored": base[:, ::-1],
                  "brighter": cv2.convertScaleAbs(base, alpha=1.15, beta=15), "trimmed": base[15:-15, 15:-15]}
        random = np.random.default_rng(0)
        others = [cv2.resize(random.integers(0, 255, (6, 6, 3), np.uint8), (400, 300), interpolation=cv2.INTER_CUBIC)
                  for _ in range(12)]
        ids = ["S01_P1"] + [f"S02_P{n}" for n in range(1, 6)] + [f"S03_P{n}" for n in range(1, 13)]
        rows = rank_pairs(ids, [base, *copies.values(), *others])
        self.assertEqual(len(rows), 18 * 17 // 2)
        top = {frozenset((r["photo_a"], r["photo_b"])) for r in rows[:15]}
        for number, name in enumerate(copies, 1):
            with self.subTest(name):
                self.assertIn(frozenset(("S01_P1", f"S02_P{number}")), top)


if __name__ == "__main__":
    unittest.main()
