"""Tests of the public experiments on invented data. The expected numbers were worked out by hand. No model runs here.

scripts/check_public_models.py tests the models and the complete pipeline on public FEI photos.
"""

import csv
import hashlib
import json
import subprocess
import sys
import tarfile
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts")]
import prepare_public
from paired_stats import draw_people, mcnemar
from publicsets import chokepoint, decide

N = float("nan")


def label_file(folder, name, frames):
    """frames: [(number, person or None, eyes)]"""
    text = "".join(f'<frame number="{n:08d}">' + (f'<person id="{p}">' + "".join(f'<{t} x="{x}" y="{y}"/>' for t, (x, y) in zip(("leftEye", "rightEye"), eyes)) + "</person>" if p else "") + "</frame>"
                   for n, p, eyes in frames)
    folder.mkdir(parents=True, exist_ok=True)
    (folder / f"{name}.xml").write_text(f'<dataset name="{name}">{text}</dataset>', "utf-8")


class LabelsTest(unittest.TestCase):
    def test_passages_walks_sessions_and_unknown_people(self):
        eyes = [(10, 10), (40, 50)]  # 30 and 40 apart, so the distance is 50.
        with tempfile.TemporaryDirectory() as folder:
            folder = Path(folder)
            label_file(folder, "P1E_S1_C1", [(0, None, []), (1, "0001", eyes), (2, "0001", eyes[:1]), (9, "0003", eyes)])
            label_file(folder, "P1E_S1_C2", [(1, "0001", eyes)])
            label_file(folder, "P2E_S1_C1.1", [(1, "0001", eyes), (5, "0002", eyes)])
            label_file(folder, "P2E_S1_C1.2", [(1, "0003", eyes)])
            passages = chokepoint.read_labels(folder)
        self.assertEqual([p.key for p in passages], ["0001@P1E_S1_C1.1", "0001@P1E_S1_C2.1", "0001@P2E_S1_C1.1", "0002@P2E_S1_C1.1", "0003@P1E_S1_C1.1", "0003@P2E_S1_C1.2"])
        self.assertEqual(len({p.walk for p in passages}), 5)  # Two cameras saw one walk of person 1.
        self.assertEqual({p.session for p in passages if p.portal == "2"}, {"P2E_S1_C1"})  # Both takes are one session.
        self.assertEqual(chokepoint.people(passages), (["0001", "0003"], ["0002"]))
        self.assertEqual([f.eye_distance for f in passages[0].frames], [50.0, None])
        self.assertEqual(passages[3].frames[0].key, "P2E_S1_C1.1/00000005")

    def test_two_people_in_one_frame_stop_the_script(self):
        with tempfile.TemporaryDirectory() as folder:
            (Path(folder) / "P1E_S1_C1.xml").write_text('<d><frame number="1"><person id="1"/><person id="2"/></frame></d>', "utf-8")
            with self.assertRaises(ValueError):
                chokepoint.read_labels(Path(folder))

    def test_the_chosen_box_must_hold_every_labelled_eye(self):
        fits = lambda *eyes: chokepoint.is_labelled_person([0, 0, 10, 10], np.array(eyes))
        self.assertTrue(fits((2, 3), (8, 3)))
        self.assertFalse(fits((2, 3), (11, 3)))
        self.assertTrue(fits((2, 3)))
        self.assertFalse(chokepoint.is_labelled_person([0, 0, 10, 10], np.zeros((0, 2))))


class CountTest(unittest.TestCase):
    """Enrolled people 0, 1 and 2, one unknown person (-1), two sessions, threshold 0.5."""

    scores = [[0.9, 0.1, 0.6],   # person 0, session 0: right. Without column 0 the best is person 2 with 0.6: accepted.
              [0.2, 0.4, 0.3],   # person 1, session 0: closest, but below the threshold: missed.
              [0.7, 0.1, 0.6],   # person 2, session 0: marks person 0: missed, and person 0 is falsely present in session 0.
              [N, N, N],         # person 0, session 1: no face: missed.
              [0.1, 0.8, 0.2],   # person 1, session 1: right.
              [0.1, 0.2, 0.55],  # unknown, session 1: marks person 2.
              [0.5, 0.1, 0.1]]   # unknown, session 1: exactly at the threshold: not accepted.
    walker, session = [0, 1, 2, 0, 1, -1, -1], [0, 0, 0, 1, 1, 1, 1]

    def test_worked_out_by_hand(self):
        self.assertEqual(decide.count(self.scores, self.walker, self.session, 3, 0.5), {
            "passages": [2, 2, 1], "right_person_is_closest": [1, 2, 0], "missed": [1, 1, 1], "left_out": [1, 0, 1],
            "sessions": [2, 2, 2], "falsely_present": [1, 0, 1], "falsely_present_by_enrolled_walkers_only": [1, 0, 0],
            "unknown_passages": [2], "unknown": [1]})

    def test_two_false_marks_in_one_session_count_once(self):
        errors = decide.count([[0.9, 0.0], [0.8, 0.0]], [1, 1], [0, 0], 2, 0.5)
        self.assertEqual((errors["falsely_present"], errors["missed"]), ([1, 0], [0, 2]))

    def test_a_tie_goes_to_the_lower_id(self):
        self.assertEqual(decide.best([[0.3, 0.3]])[0].tolist(), [0])

    def test_scores_are_not_changed(self):
        before = np.array(self.scores)
        decide.count(before, self.walker, self.session, 3, 0.5)
        np.testing.assert_array_equal(before, np.array(self.scores))


class ThresholdTest(unittest.TestCase):
    scores = [[0.9, 0.3], [0.8, 0.2], [0.4, 0.7], [0.1, 0.6]]  # Left-out scores: 0.3, 0.2, 0.4 and 0.1. Nobody is confused.
    walker, session = [0, 0, 1, 1], [0, 1, 0, 1]

    def test_worked_out_by_hand(self):
        choose = lambda limit: decide.choose_threshold(self.scores, self.walker, self.session, 2, limit)
        self.assertEqual(choose(0), 0.4)     # Nothing may be accepted: the highest left-out score.
        self.assertEqual(choose(0.25), 0.3)  # One of four may.
        self.assertEqual(choose(1), -1.0)

    def test_people_falsely_present_also_limit_it(self):
        """Person 1's second passage marks person 0 with 0.95. Leaving person 1 out changes nothing about that."""
        scores = [*self.scores[:3], [0.95, 0.6]]
        self.assertEqual(decide.choose_threshold(scores, self.walker, self.session, 2, 0), 0.95)
        self.assertEqual(sum(decide.count(scores, self.walker, self.session, 2, 0.95)["falsely_present"]), 0)

    def test_it_is_the_lowest_that_keeps_the_limit(self):
        rng = np.random.default_rng(1)
        scores, walker, session = rng.uniform(-0.2, 0.6, (300, 25)), np.repeat(np.arange(25), 12), np.tile(np.arange(12), 25)
        scores[np.arange(300), walker] += 0.3
        chosen = decide.choose_threshold(scores, walker, session, 25, 0.01)
        kept = lambda t: (lambda e: sum(e["left_out"]) <= 3 and sum(e["falsely_present"]) <= 3)(decide.count(scores, walker, session, 25, t))
        self.assertTrue(kept(chosen))
        self.assertFalse(any(kept(t) for t in np.linspace(-1, chosen - 1e-9, 400)))

    def test_unknown_people_may_not_be_used(self):
        with self.assertRaises(ValueError):
            decide.choose_threshold([[0.1]], [-1], [0], 1, 0)


class StatisticsTest(unittest.TestCase):
    def test_holm_by_hand(self):
        np.testing.assert_allclose(decide.holm([0.01, 0.04]), [0.02, 0.04])
        np.testing.assert_allclose(decide.holm([0.04, 0.03]), [0.06, 0.06])
        np.testing.assert_allclose(decide.holm([0.7, 0.9]), [1.0, 1.0])

    def test_how_many_disagreements_are_needed(self):
        self.assertGreater(decide.holm([mcnemar(0, 6), 1.0])[0], 0.05)  # 2 x 0.03125
        self.assertLess(decide.holm([mcnemar(0, 7), 1.0])[0], 0.05)     # 2 x 0.015625

    def test_not_met_needs_the_whole_interval_above_the_target(self):
        say = lambda rate, low, high: tuple(decide.verdict(rate, [low, high], 0.05).values())
        self.assertEqual(say(0.10, 0.06, 0.15), ("not met", True))           # Above
        self.assertEqual(say(0.08, 0.04, 0.12), ("not established", True))   # Across, observed rate above
        self.assertEqual(say(0.03, 0.01, 0.07), ("not established", False))  # Across, observed rate below
        self.assertEqual(say(0.01, 0.00, 0.03), ("not established", False))  # Below
        self.assertEqual(say(0.08, 0.05, 0.12), ("not established", True))   # Begins at the target
        self.assertEqual(say(0.05, 0.05 + 1e-17, 0.12), ("not established", False))

    def test_the_script_writes_each_verdict(self):
        from score_public import judge

        result = {"rate": 0.08, "count": 48, "of": 600, "bootstrap_95": [0.04, 0.12]}
        missed, present = judge("missed", result, 0.05), judge("falsely_present", result, 0.01)
        self.assertEqual(missed["text"], "Target of at most 5% missed: not established. The observed rate, 8.0% (48 of 600), was above the target; 95% bootstrap interval 4.0 to 12.0%.")
        self.assertIn("at most 1% falsely present: not met.", present["text"])
        self.assertIn("too narrow", present["text"])
        self.assertIn("was not above the target", judge("missed", result | {"rate": 0.02}, 0.05)["text"])

    def test_main_comparison_at_chokepoint(self):
        from score_public import main_comparison

        change = lambda d, low, high: {"difference": d, "bootstrap_95": [low, high]}
        present = change(0.02, 0.01, 0.03)
        compare = lambda *d: main_comparison(change(*d), present)
        self.assertTrue(compare(-0.05, -0.08, -0.01)["text"].startswith("Model B missed fewer"))
        self.assertTrue(compare(0.05, 0.01, 0.08)["text"].startswith("Model A missed fewer"))
        for ends_at_or_crosses_zero in ((-0.05, -0.08, 0.0), (0.05, 0.0, 0.08), (0.01, -0.02, 0.04), (0.0, 0.0, 0.0), (-0.05, -0.08, -1e-17)):
            result = compare(*ends_at_or_crosses_zero)
            self.assertFalse(result["difference_claimed"])
            self.assertIn("do not show that the models differ", result["text"])
        self.assertIn("falsely present was +2.0 points", compare(-0.05, -0.08, -0.01)["text"])  # Always beside it

    def test_conclusion_needs_both_conditions(self):
        from score_public import conclusion

        change = lambda d, low, high: {"difference": d, "bootstrap_95": [low, high]}
        self.assertIn("Model B recognised more", conclusion(0, 7, 0.03, change(0.03, 0.01, 0.05))["text"])
        self.assertIn("Model A recognised more", conclusion(7, 0, 0.03, change(-0.03, -0.05, -0.01))["text"])
        for adjusted, d in ((0.06, change(0.03, 0.01, 0.05)), (0.03, change(0.03, 0.0, 0.05))):
            self.assertIn("does not show that the models are equal", conclusion(0, 7, adjusted, d)["text"])


class UnpackTest(unittest.TestCase):
    def test_nested_archives_are_unpacked_once(self):
        with tempfile.TemporaryDirectory() as folder:
            folder = Path(folder)
            (folder / "a.txt").write_text("x")
            with tarfile.open(folder / "inner.tar.xz", "w:xz") as stream:
                stream.add(folder / "a.txt", "V_C1/a.txt")
            with tarfile.open(folder / "outer.tar.xz", "w:xz") as stream:
                stream.add(folder / "inner.tar.xz", "V_C1.tar.xz")
            (folder / "out").mkdir()
            prepare_public.unpack_all(folder / "outer.tar.xz", folder / "out")
            self.assertEqual([f.relative_to(folder / "out").as_posix() for f in (folder / "out").rglob("*") if f.is_file()], ["V_C1/a.txt"])

    def test_paths_outside_the_folder_are_refused(self):
        with tempfile.TemporaryDirectory() as folder:
            folder = Path(folder)
            (folder / "a.txt").write_text("x")
            with tarfile.open(folder / "bad.tar.xz", "w:xz") as stream:
                stream.add(folder / "a.txt", "../../bad.txt")
            with self.assertRaises(tarfile.FilterError):
                prepare_public.unpack(folder / "bad.tar.xz", folder / "out")


class PguFaceIndexTest(unittest.TestCase):
    """Three invented people. 206 is a copy of 125."""

    names = {1: ["img01", "img 02", "IMAGE 03", "im04"], 125: ["img01", "img02", "img03", "img04"], 206: ["img01", "img02", "img03", "img04"]}

    def setUp(self):
        self.folder = tempfile.TemporaryDirectory()
        self.addCleanup(self.folder.cleanup)
        self.root = Path(self.folder.name)
        for person, names in self.names.items():
            for n, name in enumerate(names, 1):
                day = {1: 1, 2: 1, 3: 10, 4: 10}[n] if person == 1 else {1: 10, 2: 10, 3: 1, 4: 5}[n]  # 9 and 9 days; 9 and 5 days, reversed
                self.photo(person, name, (125 if person == 206 else person) + 20 * n, f"2014:03:{day:02d} 10:00:00")
        (self.root / "extracted/Part1/1/text.txt").write_text("20")

    def photo(self, person, name, shade, taken):
        from PIL import Image

        path = self.root / f"extracted/Part1/{person}/{name}.jpg"
        path.parent.mkdir(parents=True, exist_ok=True)
        image, exif = Image.new("L", (9, 6), shade), Image.Exif()
        exif.get_ifd(0x8769)[0x9003] = taken
        image.save(path, exif=exif)

    def index(self):
        with mock.patch.object(prepare_public, "PGUFACE", self.root):
            report = prepare_public.index_pguface()
        with open(self.root / "index.csv", encoding="utf-8-sig") as stream:
            return report, {r["photo_id"]: r["condition"] for r in csv.DictReader(stream)}

    def test_names_spellings_and_the_copy(self):
        report, rows = self.index()
        self.assertEqual((report["photos"], report["people"], report["people_with_four_photos"], report["identical_files_left"]), (8, 2, 2, 0))
        self.assertEqual((report["other_files"], report["people_removed_as_exact_copies"]), ({"spelling variant": 3, ".txt": 1}, {"206": "125"}))
        self.assertEqual([rows[f"001_{n}"] for n in range(1, 5)], ["session1_bare", "session1_sunglasses", "session2_bare", "session2_sunglasses"])
        self.assertFalse([k for k in rows if k.startswith("206")])

    def test_any_other_name_stops_the_script(self):
        for name in ("img05", "img1", "photo 01", "img  01", "img01 copy"):
            self.photo(1, name, 3, "")
            with self.assertRaisesRegex(ValueError, "unexpected name"):
                self.index()
            (self.root / f"extracted/Part1/1/{name}.jpg").unlink()

    def test_a_person_who_is_not_an_exact_copy_is_never_removed(self):
        self.photo(206, "img03", 200, "2014:03:01 10:00:00")
        with self.assertRaisesRegex(ValueError, "not an exact copy"):
            self.index()

    def test_the_longer_gap_needs_both_test_photos_and_works_in_both_directions(self):
        from datetime import datetime, timedelta

        day = lambda *days: {n: datetime(2014, 3, 20) + timedelta(days=d) for n, d in zip((1, 3, 4), days)}
        people = {"a": day(0, 6, 7), "b": day(0, -6, -7), "c": day(0, 6, 5.9), "d": day(0, 3, 9), "e": day(0, 9)}  # e has no date for photo 4
        dates = {(p, n): t for p, d in people.items() for n, t in d.items()}
        self.assertEqual(prepare_public.longer_gap(sorted(people), dates), ["a", "b"])
        report, _ = self.index()
        self.assertEqual((self.root / "longer_gap.txt").read_text(), "001\n")
        self.assertEqual(report["longer_gap_list"]["people"], 1)
        self.assertEqual(report["time_between_enrolment_and_unshaven_photo"], {"people_with_both_dates": 2, "under_1_hour": 0, "under_1_day": 0, "under_6_days": 0, "enrolment_photo_taken_later": 1})


class PguFaceExtrasTest(unittest.TestCase):
    def test_longer_gap_counts_only_the_listed_people(self):
        from score_public import longer_gap

        result = longer_gap({"A": [1, 0, 1, 1], "B": [0, 0, 0, 1]}, ["1", "2", "3", "4"], ["2", "4"])
        self.assertEqual({m: (r["correct"], r["of"]) for m, r in result.items()}, {"A": (1, 2), "B": (1, 2)})

    def test_a_changed_list_is_refused(self):
        import score_public

        with tempfile.TemporaryDirectory() as folder, mock.patch.dict(score_public.ROOTS, {"pguface": Path(folder)}):
            (Path(folder) / "longer_gap.txt").write_text("001\n")
            with self.assertRaisesRegex(ValueError, "not the one in the settings"):
                score_public.longer_gap_people(Path(folder))

    def test_only_photos_with_the_same_wrong_person_in_all_models_are_listed(self):
        from score_public import same_wrong_person

        rows = lambda photo, *chosen: [[photo, "c", m, person, int(person == photo[:3])] for m, person in zip("ABC", chosen)]
        found = same_wrong_person(rows("001_3", "009", "009", "009") + rows("002_3", "009", "009", "002") + rows("003_3", "003", "003", "003")
                                  + rows("004_3", "008", "009", "007") + rows("005_3", "", "", ""))
        self.assertEqual(found, [{"photo": "001_3", "condition": "c", "person": "001", "all_models_chose": "009"}])


class Imitation(unittest.TestCase):
    """The complete path from labels to scores, with an invented embedder instead of a model."""

    def setUp(self):
        self.folder = tempfile.TemporaryDirectory()
        self.root = Path(self.folder.name)
        eyes, labels = [(1, 1), (3, 1)], self.root / "extracted/groundtruth/groundtruth"
        label_file(labels, "P1E_S1_C1", [(1, "0001", eyes), (2, "0001", eyes), (5, "0002", eyes)])
        label_file(labels, "P2E_S1_C1.1", [(1, "0001", eyes), (2, "0001", eyes), (5, "0002", eyes), (8, "0003", eyes)])
        self.write("stills", {"0001_Neutral": "yes", "0001_Smile": "no", "0002_Neutral": "yes", "0002_Smile": "yes"})
        for person in ("0001", "0002"):
            for kind in ("Neutral", "Smile"):
                path = self.root / f"extracted/Still/{kind}/ID{person}.JPG"
                path.parent.mkdir(parents=True, exist_ok=True)
                path.touch()
        self.write("portal1", {"P1E_S1_C1/00000001": "yes", "P1E_S1_C1/00000002": "no", "P1E_S1_C1/00000005": "yes"})
        self.write("portal2", {"P2E_S1_C1.1/00000001": "yes", "P2E_S1_C1.1/00000002": "yes", "P2E_S1_C1.1/00000005": "no", "P2E_S1_C1.1/00000008": "yes"})
        self.addCleanup(self.folder.cleanup)

    def write(self, part, usable):
        from publicsets.data import COLUMNS

        path = self.root / f"detections/{part}.csv"
        path.parent.mkdir(exist_ok=True)
        with open(path, "w", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, COLUMNS)
            writer.writeheader()
            writer.writerows({"key": k, "usable": u} for k, u in usable.items())

    def predict(self, vectors, order=None):
        from publicsets import predict
        from publicsets.data import Faces

        def embedder(crops):
            keys = list(crops)
            if order is not None:
                order.extend(keys)
            return np.array([np.array(vectors[k], float) / np.linalg.norm(vectors[k]) for k in keys])

        embedder.backbone = mock.Mock(crop="none")
        with mock.patch.object(Faces, "crop", lambda self, key, kind: key):
            predict.chokepoint(self.root, embedder, self.root / "run")
        return self.root / "run/chokepoint"

    vectors = {"0001_Neutral": [1, 0], "0002_Neutral": [0, 1], "0002_Smile": [0, 2],
               "P1E_S1_C1/00000001": [1, 0], "P1E_S1_C1/00000005": [3, 4],
               "P2E_S1_C1.1/00000001": [1, 0], "P2E_S1_C1.1/00000002": [0, 1], "P2E_S1_C1.1/00000008": [4, 3]}

    def test_from_labels_to_errors(self):
        from attendance.experiment import read_scores
        from publicsets.predict import table

        run = self.predict(self.vectors)
        first = read_scores(run / "portal1.csv")
        self.assertEqual(set(first), {"0001@P1E_S1_C1.1", "0002@P1E_S1_C1.1"})
        np.testing.assert_allclose(first["0002@P1E_S1_C1.1"], [0.6, 0.8])
        # Person 2 without their own column is closest to person 1 with 0.6, so this is the threshold.
        threshold = json.loads((run / "threshold.json").read_text())["threshold"]
        self.assertEqual(threshold, 0.6)
        second = read_scores(run / "portal2.csv")
        np.testing.assert_allclose(second["0001@P2E_S1_C1.1"], [0.5**0.5] * 2)  # The mean of both frames
        self.assertNotIn("0002@P2E_S1_C1.1", second)  # Its only frame has no usable face.
        self.assertEqual(set(read_scores(run / "frames.csv")), {"P2E_S1_C1.1/00000001", "P2E_S1_C1.1/00000002"})  # No unknown person
        passages = [p for p in chokepoint.read_labels(self.root / "extracted/groundtruth/groundtruth") if p.portal == "2"]
        errors = decide.count(*table(run / "portal2.csv", passages, ["0001", "0002"]), 2, threshold)
        self.assertEqual((errors["missed"], errors["unknown"], errors["falsely_present"], errors["left_out"]), ([0, 1], [1], [1, 0], [1, 0]))

    def test_only_the_listed_unreadable_images_count_as_missed(self):
        import detect_public

        bad = self.root / "cut.jpg"
        bad.write_bytes(cv2.imencode(".jpg", np.zeros((40, 40, 3), np.uint8))[1].tobytes()[:30])
        with mock.patch.object(detect_public, "detector", object()):
            row = detect_public.one(("P2E_S1_C3.2/00000211", bad, np.array([[1, 1]])))
            self.assertEqual((row["faces_found"], row["usable"]), (0, "no"))
            with self.assertRaisesRegex(ValueError, "cannot be read"):
                detect_public.one(("P2E_S1_C3.2/00000212", bad, np.array([[1, 1]])))

    def test_missed_faces_are_counted_in_each_condition(self):
        import detect_public

        for part in ("stills", "portal1", "portal2"):
            path = self.root / f"detections/{part}.csv"
            rows = [r | {"faces_found": "1", "another_box_fits": "no"} for r in csv.DictReader(path.read_text("utf-8").splitlines())]
            for row in rows:  # Portal 1: one frame without a face. Portal 2: one with a wrong box, where a smaller box fits.
                row["faces_found"] = "0" if row["key"] == "P1E_S1_C1/00000002" else "2"
                row["another_box_fits"] = "yes" if row["key"] == "P2E_S1_C1.1/00000005" else "no"
            with open(path, "w", newline="", encoding="utf-8") as stream:
                writer = csv.DictWriter(stream, list(rows[0]))
                writer.writeheader()
                writer.writerows(rows)
        report = detect_public.summary(self.root, "chokepoint")
        first, second = report["portal1"], report["portal2"]
        self.assertEqual(first["all_frames"], {"images": 3, "no_face": 1, "largest_box_is_not_the_labelled_person": 0, "of_these_another_box_fits": 0, "missed": 1, "missed_share": 0.3333})
        self.assertEqual((second["all_frames"]["missed"], second["all_frames"]["of_these_another_box_fits"]), (1, 1))
        self.assertEqual((second["passages_without_a_usable_face"], second["of_these_enrolled_people"], second["usable_frames_per_passage_min_median_max"]), (["0002@P2E_S1_C1.1"], 1, [0, 1, 2]))
        self.assertEqual(second["by_labelled_eye_distance_in_pixels"]["below 20"]["images"], 4)

    def test_the_threshold_is_saved_before_portal_2_is_used(self):
        order = []
        run = self.predict(self.vectors, order)
        self.assertLess(max(i for i, k in enumerate(order) if k.startswith("P1")), min(i for i, k in enumerate(order) if k.startswith("P2")))
        (run / "threshold.json").unlink()
        with self.assertRaisesRegex(ValueError, "before the threshold"):
            self.predict(self.vectors)

    def test_missing_detections_stop_the_run(self):
        self.write("portal2", {"P2E_S1_C1.1/00000001": "yes"})
        with self.assertRaisesRegex(ValueError, "do not fit"):
            self.predict(self.vectors)


class GateTest(unittest.TestCase):
    """A run needs an approved plan in a clean commit that is public. Uses a throwaway repository."""

    def setUp(self):
        self.folder = tempfile.TemporaryDirectory()
        self.addCleanup(self.folder.cleanup)
        base = Path(self.folder.name)
        self.root = base / "work"
        subprocess.run(["git", "init", "-q", "--bare", "-b", "main", base / "public.git"], check=True)
        subprocess.run(["git", "init", "-q", "-b", "main", self.root], check=True)
        self.git("remote", "add", "origin", str(base / "public.git"))
        self.git("config", "core.autocrlf", "false")
        self.save("docs/public_plan.md", "Status: **approved by the user on 2026-12-28.**\n")
        self.git("push", "-q", "origin", "main")

    def git(self, *args):
        return subprocess.run(["git", "-C", self.root, "-c", "user.name=t", "-c", "user.email=t@example.invalid", "-c", "core.hooksPath=none", *args],
                              check=True, capture_output=True, text=True).stdout.strip()

    def save(self, name, text):
        (self.root / name).parent.mkdir(parents=True, exist_ok=True)
        (self.root / name).write_text(text, "utf-8")
        self.git("add", ".")
        self.git("commit", "-q", "-m", "x")

    def check(self):
        import run_experiment
        import run_public

        with mock.patch.object(run_public, "ROOT", self.root), mock.patch.object(run_experiment, "ROOT", self.root):
            return run_public.approved_commit()

    def test_allowed(self):
        self.assertEqual(self.check(), self.git("rev-parse", "HEAD"))

    def test_only_the_record_may_be_ahead(self):
        public = self.git("rev-parse", "HEAD")
        self.save("results/public/predictions.json", "{}")
        self.assertEqual(self.check(), public)
        self.save("src/code.py", "x = 1")
        with self.assertRaisesRegex(ValueError, "not on the public repository"):
            self.check()

    def test_refused(self):
        (self.root / "new.txt").write_text("x")
        with self.assertRaisesRegex(ValueError, "uncommitted"):
            self.check()
        (self.root / "new.txt").unlink()
        for text in ("Status: **waiting for the user's approval.**", "It will say Status: **approved by the user on 2026-12-28.**"):
            self.save("docs/public_plan.md", text)
            self.git("push", "-q", "origin", "main")
            with self.assertRaisesRegex(ValueError, "not marked as approved"):
                self.check()


class RecordTest(unittest.TestCase):
    def test_changed_or_added_files_are_refused(self):
        import score_public

        with tempfile.TemporaryDirectory() as folder:
            folder = Path(folder)
            (folder / "portal1.csv").write_text("a")
            record = {"runs": {"public_A": {"code_sha256": "d", "sha256": {"portal1.csv": hashlib.sha256(b"a").hexdigest()}}}}
            with (mock.patch.object(score_public, "approved_commit"), mock.patch.object(score_public, "digest_of", lambda kind: "d"),
                  mock.patch.object(score_public, "git", lambda *a: json.dumps(record))):
                score_public.committed({"public_A": folder})
                (folder / "portal2.csv").write_text("b")
                with self.assertRaisesRegex(ValueError, "changed since"):
                    score_public.committed({"public_A": folder})
                (folder / "portal2.csv").unlink()
                (folder / "portal1.csv").write_text("c")
                with self.assertRaisesRegex(ValueError, "changed since"):
                    score_public.committed({"public_A": folder})


class FingerprintTest(unittest.TestCase):
    def test_the_corrected_student_run_still_has_its_fingerprint(self):
        """The new code must not change anything that the student experiment depends on.

        The original run has an older fingerprint, because the code learned to read version 2 after it.
        """
        import run_experiment
        from attendance.dataset import open_photos

        for model in ("senet50", "lvface_b"):
            record = json.loads((ROOT / run_experiment.record_file("students_v2", model)).read_text("utf-8"))
            self.assertEqual(run_experiment.code_digest(open_photos("students_v2")), record["code_sha256"])


if __name__ == "__main__":
    unittest.main()
