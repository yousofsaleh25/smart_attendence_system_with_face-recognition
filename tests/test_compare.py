"""Tests of the scoring script. The expected numbers were worked out by hand. No student prediction is read.

The refusal tests use invented photos and a throwaway git repository.
"""

import csv
import hashlib
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts"), str(ROOT / "tests")]
import compare
import run_experiment
from attendance.experiment import write_scores
from attendance.scoring import ScoresHidden
from paired_stats import binomial_interval, bootstrap_interval, conclusion, draw_people, mcnemar
from test_pipeline import ToyPhotos, toy_config


class McNemarTest(unittest.TestCase):
    def test_worked_out_by_hand(self):
        self.assertEqual(mcnemar(0, 0), 1.0)
        self.assertEqual(mcnemar(6, 0), 2 / 64)  # 0.03125: the smallest number that can reach p < 0.05.
        self.assertEqual(mcnemar(0, 6), 2 / 64)
        self.assertEqual(mcnemar(5, 0), 2 / 32)  # 0.0625: five are not enough.
        self.assertEqual(mcnemar(8, 2), 2 * (1 + 10 + 45) / 1024)
        self.assertEqual(mcnemar(3, 3), 1.0)


class BinomialTest(unittest.TestCase):
    def test_worked_out_by_hand(self):
        low, high = binomial_interval(10, 10)  # No errors: the lower end solves p^10 = 0.025.
        self.assertAlmostEqual(low, 0.025 ** (1 / 10), 12)
        self.assertEqual(high, 1.0)
        low, high = binomial_interval(0, 10)
        self.assertEqual(low, 0.0)
        self.assertAlmostEqual(high, 1 - 0.025 ** (1 / 10), 12)
        low, high = binomial_interval(1, 2)  # The ends solve p^2 + 2p(1-p) = 0.025 and (1-p)^2 + 2p(1-p) = 0.025.
        self.assertAlmostEqual(low, 1 - 0.975**0.5, 12)
        self.assertAlmostEqual(high, 0.975**0.5, 12)


class BootstrapTest(unittest.TestCase):
    def test_whole_people_are_drawn_and_photos_are_pooled(self):
        """One person with 1 right photo of 1, one with 0 of 3. A sample holds the first person 0, 1 or 2 times."""
        draws = np.array([[0, 0], [0, 1], [1, 0], [1, 1]])
        with mock.patch("numpy.percentile", side_effect=lambda values, q: values):
            self.assertEqual(bootstrap_interval([1, 0], [1, 3], draws), [1.0, 0.25, 0.25, 0.0])  # 1/4, not the mean of 1 and 0.

    def test_two_people_by_hand(self):
        """The samples give 0, 1/2 and 1 with chances of 1/4, 1/2 and 1/4, so the interval is 0 to 1."""
        self.assertEqual(bootstrap_interval([2, 0], [2, 2], draw_people(2)), [0.0, 1.0])

    def test_equal_people_give_no_width_and_draws_are_as_planned(self):
        self.assertEqual(bootstrap_interval([3] * 25, [4] * 25, draw_people(25)), [0.75, 0.75])
        self.assertEqual(draw_people(25).shape, (10_000, 25))
        np.testing.assert_array_equal(draw_people(25), np.random.default_rng(42).integers(0, 25, (10_000, 25)))


class WordingTest(unittest.TestCase):
    def test_a_difference_is_claimed_only_if_both_conditions_hold(self):
        claimed = lambda *a: conclusion(*a)["difference_claimed"]
        self.assertTrue(claimed(0, 6, 0.05, [0.01, 0.1]))
        self.assertTrue(claimed(6, 0, -0.05, [-0.1, -0.01]))
        self.assertFalse(claimed(0, 6, 0.05, [0.0, 0.1]))  # The interval touches zero.
        self.assertFalse(claimed(0, 6, 0.05, [-0.01, 0.1]))
        self.assertFalse(claimed(0, 5, 0.05, [0.01, 0.1]))  # p = 0.0625
        self.assertFalse(claimed(0, 0, 0.0, [0.0, 0.0]))

    def test_text(self):
        self.assertIn("Model B recognised more of these photos than model A", conclusion(0, 6, 0.05, [0.01, 0.1])["text"])
        self.assertIn("Model A recognised more of these photos than model B", conclusion(6, 0, -0.05, [-0.1, -0.01])["text"])
        text = conclusion(1, 3, 0.02, [-0.01, 0.05])["text"]
        for part in ("cannot separate the two models", "does not show that the models are equal", "at least 6 are needed"):
            self.assertIn(part, text)


def make_runs(work, photos, config, wrong, modes):
    """Write finished runs of both models. `wrong` is {(model, condition): photos that the model gets wrong}."""
    longer = {p: max(f["box"][2] - f["box"][0], f["box"][3] - f["box"][1]) for p, f in photos.faces.items()}
    for model in compare.MODELS.values():
        folder = work / "runs/students" / model
        seeds = [config["seeds"]["main"], *config["seeds"]["extra"]]
        for condition in [f"{m}_seed{s}" for m in config["modes"] for s in seeds] + ["no_training"] + [f"face{s}px" for s in config["smaller_faces"]]:
            ids = sorted(p for p in photos.detected if "px" not in condition or longer[p] >= int(condition[4:-2]))
            scores = np.zeros((len(ids), len(photos.people)))
            for row, p in zip(scores, ids):
                row[(photos.label[p] + (p in wrong.get((model, condition), ()))) % len(photos.people)] = 1
            write_scores(folder / "predictions" / f"{condition}.csv", photos.people, ids, scores)
        (folder / "choices").mkdir()
        for t in range(1, 6):
            choice = {"mode": modes[model][t - 1], **{m: {"setting": 0, "epochs": 1, "total": 0} for m in config["modes"]}}
            (folder / "choices" / f"test{t}.json").write_text(json.dumps(choice))


class CompareTest(unittest.TestCase):
    """34 invented photos of 8 people. One photo has no detected face."""

    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.work, self.config = Path(folder.name), toy_config()
        self.photos = ToyPhotos(undetected=["F01_P1"])
        fold = {r["photo_id"]: int(r["fold"]) for r in self.photos.rows}
        first = sorted(p for p in self.photos.detected if fold[p] == 1)
        other = sorted(p for p in self.photos.detected if fold[p] != 1)
        self.a_tuned, self.a_frozen, self.b_frozen = first[:2], other[:5], other[4:6]
        # A chose fine-tuned for fold 1 and frozen elsewhere, so its frozen errors in fold 1 must not count.
        wrong = {("senet50", "fine_tuned_seed42"): self.a_tuned + other[7:9], ("senet50", "frozen_seed42"): first[2:5] + self.a_frozen,
                 ("lvface_b", "frozen_seed42"): self.b_frozen}
        make_runs(self.work, self.photos, self.config, wrong, {"senet50": ["fine_tuned"] + ["frozen"] * 4, "lvface_b": ["frozen"] * 5})
        self.runs = {m: compare.Run(self.work / "runs/students" / n, self.photos, self.config) for m, n in compare.MODELS.items()}

    def test_main_comparison_by_hand(self):
        result = compare.compare(self.photos, self.runs, self.config)["main_comparison"]
        # A: 2 errors in fold 1, 5 elsewhere and 1 undetected face. B: 2 errors and the undetected face. One photo is wrong in both.
        self.assertEqual((result["A"]["correct"], result["B"]["correct"], result["A"]["photos"]), (26, 31, 34))
        self.assertEqual(result["counts"], {"both right": 25, "only A right": 1, "only B right": 6, "both wrong": 2})
        self.assertEqual(result["exact_mcnemar_p"], 2 * (1 + 7) / 128)
        self.assertEqual(result["difference_B_minus_A"], 5 / 34)
        self.assertEqual(result["A"]["accuracy_on_detected_faces"], 26 / 33)
        self.assertFalse(result["conclusion"]["difference_claimed"])  # p = 0.125

    def test_intervals_match_a_plain_calculation(self):
        result = compare.compare(self.photos, self.runs, self.config)["main_comparison"]
        right = {m: compare.right_photos(self.photos, self.runs[m].predictions["chosen_seed42"]) for m in "AB"}
        groups = [[p for p in self.photos.label if self.photos.label[p] == k] for k in range(8)]
        values = {"A": [], "B": [], "B-A": []}
        for draw in np.random.default_rng(42).integers(0, 8, (10_000, 8)).tolist():
            sample = [p for k in draw for p in groups[k]]
            a, b = (sum(p in right[m] for p in sample) / len(sample) for m in "AB")
            values["A"].append(a), values["B"].append(b), values["B-A"].append(b - a)
        for name, found in (("A", result["A"]["bootstrap_95"]), ("B", result["B"]["bootstrap_95"]), ("B-A", result["bootstrap_95"])):
            np.testing.assert_allclose(found, np.percentile(values[name], [2.5, 97.5]), atol=1e-12)

    def test_macro_f1_undetected_face_and_tie_by_hand(self):
        photos = ToyPhotos()
        photos.label = {"F01_P1": 0, "F01_P2": 0, "F01_P3": 0, "F02_P1": 1, "F03_P1": 2}
        photos.people, photos.detected = ["F01", "F02", "F03"], {"F01_P1", "F01_P2", "F02_P1", "F03_P1"}  # F01_P3 has no face.
        result = compare.summary(photos, {"F01_P1": [9, 1, 1], "F01_P2": [1, 9, 1], "F02_P1": [1, 9, 1], "F03_P1": [5, 1, 5]}, draw_people(3))
        # The tie goes to F01. F01: 1 right of 3, named twice, 2/5. F02: 1 right of 1, named twice, 2/3. F03: 0.
        self.assertAlmostEqual(result["macro_f1"], (2 / 5 + 2 / 3 + 0) / 3)
        self.assertEqual((result["correct"], result["accuracy"], result["accuracy_on_detected_faces"]), (2, 2 / 5, 2 / 4))

    def test_a_model_without_errors(self):
        photos = ToyPhotos()
        perfect = {p: np.eye(8)[k].tolist() for p, k in photos.label.items()}
        result = compare.summary(photos, perfect, draw_people(8))
        self.assertTrue(result["no_errors"])
        self.assertEqual(result["bootstrap_95"], [1.0, 1.0])
        self.assertAlmostEqual(result["exact_binomial_95"][0], 0.025 ** (1 / 34), 12)

    def test_smaller_faces_use_the_same_photos_before_and_after(self):
        """Only faces of at least 30 pixels remain at that size. In the invented photos the face is 32 to 76 pixels."""
        for run in self.runs.values():
            for p in ("F01_P2", "F01_P3"):
                del run.predictions["face30px"][p]
        entry = compare.compare(self.photos, self.runs, self.config)["descriptive_without_tests"]["smaller_faces"]["30 pixels"]
        kept = self.photos.detected - {"F01_P2", "F01_P3"}
        wrong = set(self.a_tuned + self.a_frozen) & kept
        self.assertEqual((entry["photos"], entry["shrunken"]["A"]["correct"]), (31, 31))
        self.assertEqual(entry["same photos before shrinking"]["A"]["correct"], 31 - len(wrong))
        self.assertEqual(entry["same photos before shrinking"]["A"]["photos"], 31)

    def test_same_input_gives_identical_files(self):
        for name in ("one", "two"):
            runs = {m: compare.Run(self.work / "runs/students" / n, self.photos, self.config) for m, n in compare.MODELS.items()}
            compare.write_results(self.work / name, compare.compare(self.photos, runs, self.config), compare.tables(self.photos, runs))
        for file in ("comparison.json", "per_photo.csv", "per_student.csv"):
            self.assertEqual((self.work / "one" / file).read_bytes(), (self.work / "two" / file).read_bytes())
        with open(self.work / "one/per_photo.csv", newline="") as stream:
            rows = {r["photo_id"]: r for r in csv.DictReader(stream)}
        self.assertEqual((len(rows), rows["F01_P1"]["face_detected"], rows["F01_P1"]["A_chosen_seed42"]), (34, "no", ""))
        with open(self.work / "one/per_student.csv", newline="") as stream:
            self.assertEqual(sum(int(r["B_chosen_seed42"]) for r in csv.DictReader(stream)), 31)


class ProtectionTest(unittest.TestCase):
    """Every condition for scoring is met first. Each test then breaks one of them."""

    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        base = Path(folder.name)
        self.root, self.work = base / "repository", base / "work"
        self.photos, config = ToyPhotos("S"), toy_config()
        self.photos.name = "students"
        make_runs(self.work, self.photos, config, {}, {m: ["frozen"] * 5 for m in compare.MODELS.values()})
        subprocess.run(["git", "init", "-q", "--bare", "-b", "main", str(base / "public")], check=True)
        subprocess.run(["git", "init", "-q", "-b", "main", str(self.root)], check=True)
        self.git("remote", "add", "origin", str(base / "public"))
        for name in compare.MODELS.values():
            self.write_record(name)
        self.publish()
        for target, value in ((compare, {"ROOT": self.root, "WORK": self.work, "code_digest": lambda photos: "same code"}), (run_experiment, {"ROOT": self.root})):
            patch = mock.patch.multiple(target, **value)
            patch.start()
            self.addCleanup(patch.stop)

    def git(self, *args):
        subprocess.run(["git", "-C", str(self.root), "-c", "user.name=t", "-c", "user.email=t@example.invalid", "-c", "core.autocrlf=false", *args],
                       check=True, capture_output=True)

    def write_record(self, name, **changes):
        folder = self.work / "runs/students" / name
        record = {"photos": "students", "model": name, "code_sha256": "same code", "commit": "x",
                  "sha256": {f.relative_to(folder).as_posix(): hashlib.sha256(f.read_bytes()).hexdigest() for f in folder.rglob("*") if f.is_file()}} | changes
        (self.root / "results").mkdir(exist_ok=True)
        (self.root / f"results/predictions_{name}.json").write_text(json.dumps(record))

    def publish(self, push=True):
        self.git("add", "-A")
        self.git("commit", "-q", "--allow-empty", "-m", "t")
        if push:
            self.git("push", "-q", "origin", "main")

    def assertRefused(self, reason, allowed=True):
        with self.assertRaisesRegex(ValueError, reason):
            compare.release(self.photos, allowed)

    def test_allowed_when_everything_is_right(self):
        photos, _ = compare.release(self.photos, True)
        self.assertFalse(photos.scores_hidden)
        self.assertTrue(self.photos.scores_hidden)  # The original stays protected.

    def test_without_the_option(self):
        self.assertRefused("only with --score-students", allowed=False)

    def test_uncommitted_change(self):
        (self.root / "note.txt").write_text("x")
        self.assertRefused("uncommitted changes")

    def test_commit_that_is_not_public(self):
        self.publish(push=False)
        self.assertRefused("not on the public repository")

    def test_only_the_records_of_version_2_may_be_ahead_of_the_public_code(self):
        public = run_experiment.published_commit()
        for model in compare.MODELS.values():
            (self.root / f"results/predictions_v2_{model}.json").write_text("{}")
            self.publish(push=False)
            self.assertEqual(run_experiment.published_commit(), public)
        (self.root / "code.py").write_text("changed")
        self.publish(push=False)
        self.assertRefused("not on the public repository")

    def test_record_of_version_1_that_is_not_public(self):
        self.write_record("senet50", note="changed")
        self.publish(push=False)
        self.assertRefused("not on the public repository")

    def test_record_that_is_not_committed(self):
        for model in compare.MODELS.values():
            with self.subTest(model):
                self.git("rm", "-q", "--cached", f"results/predictions_{model}.json")
                (self.root / ".gitignore").write_text("results/\n")
                self.publish()
                self.assertRefused(f"record of {model} is not committed")
                self.git("add", "-f", f"results/predictions_{model}.json")
                self.publish()

    def test_changed_missing_and_added_files(self):
        file = self.work / "runs/students/lvface_b/predictions/frozen_seed42.csv"
        whole = file.read_bytes()
        file.write_bytes(whole.replace(b"1", b"2", 1))
        self.assertRefused("a file of lvface_b changed")
        file.unlink()
        self.assertRefused("missing or were added")
        file.write_bytes(whole)
        compare.release(self.photos, True)
        file.with_name("extra.csv").write_bytes(whole)
        self.assertRefused("missing or were added")

    def test_other_code_or_another_run(self):
        self.write_record("senet50", code_sha256="other code")
        self.publish()
        self.assertRefused("senet50 ran with other code")
        self.write_record("senet50", model="lvface_b")
        self.publish()
        self.assertRefused("belongs to another run")

    def test_scores_stay_hidden_without_release(self):
        config = toy_config()
        runs = {m: compare.Run(self.work / "runs/students" / n, self.photos, config) for m, n in compare.MODELS.items()}
        with self.assertRaises(ScoresHidden):
            compare.compare(self.photos, runs, config)


if __name__ == "__main__":
    unittest.main()
