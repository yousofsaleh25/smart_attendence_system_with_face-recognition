"""Tests of the parts of the pipeline where a mistake would silently change results.

A small invented backbone and invented photos make them fast. The last class uses both real backbones and public
practice photos. No student photo is opened.
"""

import copy
import json
import re
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch
import yaml

sys.path[:0] = [str(Path(__file__).resolve().parents[1] / d) for d in ("src", "scripts")]
from attendance import augment
from attendance.backbones import BACKBONES, Backbone
from attendance.dataset import PRACTICE, open_photos
from attendance.experiment import Experiment, check_predictions, choose, read_scores, shrink
from attendance.faces import make_crops
from attendance.photos import ROOT
from attendance.scoring import ScoresHidden, score
from attendance.splits import assign_folds, inner_splits, outer_split
from attendance.training import Trainer
from run_experiment import code_digest

CONFIG = yaml.safe_load((ROOT / "configs/experiment.yaml").read_text("utf-8"))
CROPS = yaml.safe_load((ROOT / "configs/detection.yaml").read_text("utf-8"))["crops"]


class ToyNet(torch.nn.Module):
    def __init__(self):
        super().__init__()
        torch.manual_seed(0)
        self.first, self.norm = torch.nn.Conv2d(3, 6, 5, 4), torch.nn.BatchNorm2d(6)
        self.last, self.last_norm = torch.nn.Conv2d(6, 12, 3, 2), torch.nn.BatchNorm2d(12)

    def early(self, x):
        return torch.relu(self.norm(self.first(x)))

    def late(self, x):
        return self.last_norm(self.last(x)).mean((2, 3))


TOY = Backbone("toy", "toy", lambda images: torch.from_numpy(np.stack(images).astype(np.float32).transpose(0, 3, 1, 2) / 255), ToyNet, 12,
               lambda m: [m.last, m.last_norm])


class ToyPhotos:
    """Eight invented people. Each has a colour pattern, so the photos can be told apart, but not perfectly."""

    def __init__(self, prefix="F", undetected=()):
        counts = [5, 5, 5, 4, 4, 3, 3, 5]
        names = [f"{prefix}{k:02d}_P{n}" for k, c in enumerate(counts, 1) for n in range(1, c + 1)]
        self.rows = assign_folds({p: f"{p[:3]}_G{p[-1]}" for p in names}, 42)
        self.people = sorted({p[:3] for p in names})
        self.label = {p: self.people.index(p[:3]) for p in names}
        self.detected = set(names) - set(undetected)
        self.faces = {p: {"box": np.array([8.0, 8, 8 + 20 + 8 * self.label[p], 40]), "landmarks": np.array([[12.0, 14], [24, 14], [18, 20], [13, 28], [23, 28]])}
                      for p in self.detected}
        self.asked = []

    scores_hidden = property(lambda self: any(not p.startswith("F") for p in self.label))

    def crop(self, photo, kind):
        pattern = np.random.default_rng(self.label[photo]).integers(60, 200, (4, 4, 3))
        noise = np.random.default_rng(1000 + sorted(self.label).index(photo)).integers(-55, 55, (32, 32, 3))
        return np.clip(np.kron(pattern, np.ones((8, 8, 1), int)) + noise, 0, 255).astype(np.uint8)

    def original(self, photo):
        return np.kron(self.crop(photo, ""), np.ones((3, 3, 1), np.uint8))


def toy_config(**training):
    config = copy.deepcopy(CONFIG)
    config["epochs"], config["seeds"] = [1, 2, 4], {"main": 42, "extra": [43]}
    config["smaller_faces"] = [30, 16]
    config["training"].update(training)
    return config


def toy_trainer(photos=None, **training):
    return Trainer(TOY, photos or ToyPhotos(), toy_config(**training), device="cpu")


FAST = {"head_lr": 0.01, "backbone_lr": 0.01}



class AugmentTest(unittest.TestCase):
    def test_values_do_not_depend_on_the_model_the_fold_or_the_call_order(self):
        settings = CONFIG["augmentation"]
        first = augment.draw(settings, 42, 3, "F01_P1")
        augment.draw(settings, 42, 3, "F02_P1")
        self.assertEqual(first, augment.draw(settings, 42, 3, "F01_P1"))
        for other in ((43, 3, "F01_P1"), (42, 4, "F01_P1"), (42, 3, "F01_P2")):
            self.assertNotEqual(first, augment.draw(settings, *other))

    def test_both_models_ask_for_the_same_values_and_order(self):
        seen = []
        real_draw, real_order = augment.draw, augment.order
        try:
            for size in (32, 64):
                calls = []
                augment.draw = lambda *a: calls.append((a[1:], real_draw(*a))) or real_draw(*a)
                augment.order = lambda *a: calls.append(real_order(*a)) or real_order(*a)
                photos = ToyPhotos()
                photos.crop = lambda p, kind, s=size: np.full((s, s, 3), 100, np.uint8)
                trainer = toy_trainer(photos)
                train, _ = outer_split(photos.rows, 1)
                trainer.train("fine_tuned", FAST, train, photos.label, 42, [2])
                seen.append(calls)
        finally:
            augment.draw, augment.order = real_draw, real_order
        self.assertEqual(seen[0], seen[1])
        self.assertGreater(len(seen[0]), 50)

    def test_ranges_and_geometry(self):
        draws = [augment.draw(CONFIG["augmentation"], 1, e, "x") for e in range(3000)]
        self.assertAlmostEqual(np.mean([d["flip"] for d in draws]), 0.5, delta=0.04)
        for key, name in (("rotation", "rotation_degrees"), ("scale", "scale"), ("brightness", "brightness"), ("contrast", "contrast")):
            low, high = CONFIG["augmentation"][name]
            values = [d[key] for d in draws]
            self.assertTrue(low <= min(values) < low + 0.02 * (high - low) and high - 0.02 * (high - low) < max(values) <= high)
        still = {"flip": False, "rotation": 0, "scale": 1, "shift": (0, 0), "brightness": 1, "contrast": 1}
        crop = np.random.default_rng(0).integers(0, 255, (40, 40, 3), np.uint8)
        np.testing.assert_array_equal(augment.apply(crop, still), crop)
        np.testing.assert_array_equal(augment.apply(crop, still | {"flip": True}), crop[:, ::-1])
        moved = augment.apply(crop, still | {"shift": (0.05, -0.05)})  # 2 pixels right and 2 up.
        np.testing.assert_array_equal(moved[:-2, 2:], crop[2:, :-2])
        np.testing.assert_allclose(augment.apply(crop, still | {"brightness": 0.5}), crop * 0.5)


class TrainingTest(unittest.TestCase):
    def setUp(self):
        self.photos = ToyPhotos()
        self.train = outer_split(self.photos.rows, 1)[0]

    def run_training(self, trainer, mode="fine_tuned", epochs=(4,), seed=42):
        found = {}
        losses = trainer.train(mode, FAST, self.train, self.photos.label, seed, list(epochs), lambda e, head: found.update(
            {e: (head.clone(), {k: p.detach().clone() for k, p in trainer.late.items()})}))
        return losses, found

    def assertSame(self, a, b):
        self.assertTrue(torch.equal(a[0], b[0]) and all(torch.equal(a[1][k], b[1][k]) for k in a[1]))

    def test_first_head_is_the_mean_training_embedding(self):
        trainer = toy_trainer(self.photos)
        head = trainer.first_head(self.train, self.photos.label)
        model = TOY.build("cpu")
        for person in range(len(self.photos.people)):
            rows = []
            for photo in (p for p in self.train if self.photos.label[p] == person):
                with torch.no_grad():
                    e = model.late(model.early(TOY.prepare([self.photos.crop(photo, "")])))[0].double()
                rows.append(e / e.norm())
            mean = torch.stack(rows).mean(0)
            torch.testing.assert_close(head[person].double(), mean / mean.norm(), atol=1e-6, rtol=0)

    def test_saved_epochs_equal_separate_runs(self):
        for mode in ("frozen", "fine_tuned"):
            _, together = self.run_training(toy_trainer(self.photos), mode, (1, 2, 4))
            for epoch in (1, 2, 4):
                _, alone = self.run_training(toy_trainer(self.photos), mode, (epoch,))
                self.assertSame(together[epoch], alone[epoch])

    def test_same_seed_repeats_and_earlier_runs_leave_no_trace(self):
        trainer = toy_trainer(self.photos)
        first_losses, first = self.run_training(trainer)
        self.run_training(trainer, seed=43)
        again_losses, again = self.run_training(trainer)
        self.assertEqual(first_losses, again_losses)
        self.assertSame(first[4], again[4])

    def test_accumulated_gradients_equal_one_large_batch(self):
        _, whole = self.run_training(toy_trainer(self.photos))
        _, parts = self.run_training(toy_trainer(self.photos, micro_batch=5))
        torch.testing.assert_close(whole[4][0], parts[4][0], atol=1e-4, rtol=1e-4)
        for k in whole[4][1]:
            torch.testing.assert_close(whole[4][1][k], parts[4][1][k], atol=1e-4, rtol=1e-3)

    def test_only_the_intended_tensors_change(self):
        for mode, moving in (("frozen", set()), ("fine_tuned", {"last.weight", "last.bias"})):
            trainer = toy_trainer(self.photos)
            before = {k: v.clone() for k, v in trainer.model.state_dict().items()}
            losses, _ = self.run_training(trainer, mode)
            after = trainer.model.state_dict()
            self.assertEqual({k for k in before if not torch.equal(before[k], after[k])}, moving)  # Batch norm included.
            self.assertLess(losses[-1], losses[0])
            self.assertFalse(trainer.model.training)

    def test_undetected_photos_are_never_trained_on_or_predicted(self):
        photos = ToyPhotos(undetected=["F01_P1", "F02_P3"])
        trainer = toy_trainer(photos)
        trainer.changed = lambda seed, epoch, p: self.assertIn(p, photos.detected) or photos.crop(p, "").astype(np.float32)
        train, held = outer_split(photos.rows, 1)
        head = trainer.first_head([p for p in train if p in photos.detected], photos.label)
        trainer.train("fine_tuned", FAST, train, photos.label, 42, [1])
        self.assertEqual(set(trainer.predict("frozen", [r["photo_id"] for r in photos.rows], head)[0]), photos.detected)


class ChoiceTest(unittest.TestCase):
    EPOCHS = [5, 10]

    def pick(self, frozen, tuned):
        make = lambda rows: [dict(zip(self.EPOCHS, row)) for row in rows]
        c = choose({"frozen": make(frozen), "fine_tuned": make(tuned)}, self.EPOCHS)
        return c["mode"], (c["frozen"]["setting"], c["frozen"]["epochs"]), (c["fine_tuned"]["setting"], c["fine_tuned"]["epochs"])

    def test_highest_total_then_fewer_epochs_then_lower_rate_then_frozen(self):
        self.assertEqual(self.pick([[1, 2], [3, 9]], [[1, 1], [8, 2]]), ("frozen", (1, 10), (1, 5)))
        self.assertEqual(self.pick([[1, 7], [7, 7]], [[0, 0], [0, 8]]), ("fine_tuned", (1, 5), (1, 10)))  # Epochs before rate.
        self.assertEqual(self.pick([[7, 7], [7, 7]], [[7, 7], [7, 7]]), ("frozen", (0, 5), (0, 5)))

    def test_settings_must_be_listed_from_the_lowest_rate(self):
        trainer = toy_trainer()
        trainer.config["modes"]["frozen"].reverse()
        with self.assertRaisesRegex(ValueError, "lowest learning rate"):
            Experiment(trainer, Path("unused"), CROPS)


class ExperimentTest(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.folder, self.lines = Path(folder.name), []

    def make(self, photos=None, folder="run"):
        trainer = toy_trainer(photos)
        experiment = Experiment(trainer, self.folder / folder, CROPS, log=self.lines.append)
        # The invented backbone takes 32-pixel images, so cut the middle of the 112-pixel crop.
        predict = trainer.predict
        trainer.backbone = Backbone("toy", "lvface_112", TOY.prepare, ToyNet, 12, TOY.late_modules)
        trainer.predict = lambda mode, ids, head, images=None: predict(mode, ids, head, images and [i[40:72, 40:72] for i in images])
        return experiment

    def files(self, folder="run"):
        base = self.folder / folder
        return {str(p.relative_to(base)): p.read_bytes() for p in base.rglob("*") if p.is_file() and p.parent.name != "choices" and p.suffix != ".pt"}

    def test_test_photos_are_never_used_before_the_test(self):
        experiment = self.make()
        uses, trainer = [], experiment.trainer
        train, predict = trainer.train, trainer.predict
        trainer.train = lambda mode, s, ids, *a: uses.append(("train", set(ids))) or train(mode, s, ids, *a)
        trainer.predict = lambda mode, ids, *a: uses.append(("predict", set(ids))) or predict(mode, ids, *a)
        experiment.validate()
        position = 0
        for t in range(1, 6):
            test = set(outer_split(experiment.photos.rows, t)[1])
            for v, inner_train, held in inner_splits(experiment.photos.rows, t, experiment.photos.detected):
                for _ in range(4):  # Two modes with two settings each.
                    self.assertEqual(uses[position], ("train", set(inner_train)))
                    for kind, ids in uses[position : position + 4]:  # One training run and three saved epochs.
                        self.assertFalse(ids & test)
                        self.assertEqual(ids, set(inner_train) if kind == "train" else set(held))
                    position += 4
        self.assertEqual(position, len(uses))

    def test_choice_does_not_change_when_test_photos_change(self):
        totals = []
        for folder in ("a", "b"):
            photos = ToyPhotos()
            if folder == "b":
                test, crop = set(outer_split(photos.rows, 1)[1]), photos.crop
                photos.crop = lambda p, kind: 255 - crop(p, kind) if p in test else crop(p, kind)
            experiment = self.make(photos, folder)
            experiment.validate()
            experiment.choose_all()
            totals.append(experiment.choice(1)["totals"])
        self.assertEqual(*totals)

    def test_interrupted_run_continues_to_the_same_files(self):
        self.make().run()
        whole, calls = self.files(), [0]
        broken = self.make(folder="stopped")
        train = broken.trainer.train

        def stop(*a):
            calls[0] += 1
            if calls[0] in (7, 90):
                raise KeyboardInterrupt
            return train(*a)

        broken.trainer.train = stop
        for _ in range(2):
            with self.assertRaises(KeyboardInterrupt):
                broken.run()
        broken.run()
        runs = 5 * 4 * 4 + 5 * 2 * 2
        self.assertEqual(calls[0], runs + 2)  # Only the two interrupted runs were repeated.
        self.assertEqual(self.files("stopped"), whole)
        before = calls[0]
        broken.run()
        self.assertEqual(calls[0], before)

    def test_predictions_need_all_choices_first(self):
        experiment = self.make()
        experiment.validate()
        for step in (experiment.test, experiment.without_training, experiment.smaller_faces):
            with self.assertRaisesRegex(ValueError, "all choices must be saved"):
                step()

    def test_saved_model_gives_the_saved_predictions(self):
        experiment = self.make()
        experiment.run()
        for mode in ("frozen", "fine_tuned"):
            held = outer_split(experiment.photos.rows, 2)[1]
            photos, scores = experiment.trainer.predict("fine_tuned", held, experiment.load(2, mode))
            saved = read_scores(experiment.path("parts", f"{mode}_seed42", "test2.csv"))
            torch.testing.assert_close(scores, torch.tensor([saved[p] for p in photos]), atol=1e-4, rtol=0)

    def test_student_runs_show_and_calculate_no_score(self):
        experiment = self.make(ToyPhotos("S"))
        counts = experiment.run()
        self.assertEqual(counts["frozen_seed42"], 34)
        allowed = (r"validation run \d+ of 80: loss [\d.e+-]+ to [\d.e+-]+, \d+ s|choices saved for 5 test folds|final run \d+ of 20 saved|"
                   r"predictions without training saved|predictions on smaller faces saved|\d+ prediction files are complete")
        for line in self.lines:
            self.assertRegex(line, re.compile(rf"(?:{allowed})\Z"))
        with self.assertRaises(ScoresHidden):
            score(experiment.photos, read_scores(experiment.path("predictions", "frozen_seed42.csv")))
        self.assertEqual(len(json.loads(experiment.path("choices", "test1.json").read_text())["salt"]), 64)

    def test_final_runs_always_take_the_same_number_of_epochs(self):
        experiment = self.make()
        experiment.run()
        for path in experiment.path("losses").glob("final_*"):
            self.assertEqual(len(json.loads(path.read_text())), 4)

    def test_incomplete_or_broken_predictions_are_noticed(self):
        good = {"a": [1.0, 2.0], "b": [0.0, 1.0]}
        check_predictions("x", good, {"a", "b"}, 2)
        for bad in ({"a": [1.0, 2.0]}, good | {"c": [1.0, 2.0]}, good | {"a": [1.0]}, good | {"a": [1.0, float("nan")]}):
            with self.assertRaises(ValueError):
                check_predictions("x", bad, {"a", "b"}, 2)


class ScoringTest(unittest.TestCase):
    def test_scores_worked_out_by_hand_with_failed_detections(self):
        photos = ToyPhotos()
        photos.label = {"F01_P1": 0, "F01_P2": 0, "F01_P3": 0, "F02_P1": 1, "F02_P2": 1, "F03_P1": 2}
        photos.people, photos.detected = ["F01", "F02", "F03"], {"F01_P1", "F01_P2", "F02_P1", "F02_P2", "F03_P1"}  # F01_P3 failed.
        guesses = {"F01_P1": [9, 1, 1], "F01_P2": [1, 9, 1], "F02_P1": [1, 9, 1], "F02_P2": [1, 9, 1], "F03_P1": [5, 1, 5]}  # A tie goes to F01.
        result = score(photos, guesses)
        self.assertEqual((result["correct"], result["photos"]), (3, 6))
        self.assertAlmostEqual(result["accuracy_on_detected_faces"], 3 / 5)
        # F01: 1 right of 3 photos, named twice, 2/5. F02: 2 right of 2, named three times, 4/5. F03: 0.
        self.assertAlmostEqual(result["macro_f1"], (2 / 5 + 4 / 5 + 0) / 3)
        with self.assertRaisesRegex(ValueError, "one prediction for each photo"):
            score(photos, {k: v for k, v in guesses.items() if k != "F01_P1"})

    def test_real_student_photos_are_hidden_and_practice_photos_are_not(self):
        students = open_photos("students")
        self.assertTrue(students.scores_hidden)
        with self.assertRaises(ScoresHidden):
            score(students, {p: [0.0] * 25 for p in students.detected})
        self.assertFalse(open_photos("practice").scores_hidden)

    def test_version_2_differs_only_in_one_wrongly_chosen_face(self):
        first, second = open_photos("students"), open_photos("students_v2")
        self.assertEqual((first.rows, first.label), (second.rows, second.label))
        self.assertEqual(first.detected - second.detected, {"S15_P5"})
        self.assertFalse(second.detected - first.detected)
        self.assertTrue(second.scores_hidden)
        self.assertNotEqual(code_digest(first), code_digest(second))
        for t in range(1, 6):  # The photo is still tested, so that it counts as an error, and no student loses all training photos.
            self.assertEqual(outer_split(first.rows, t), outer_split(second.rows, t))
            for _, train, _ in inner_splits(second.rows, t, second.detected):
                self.assertEqual({second.label[p] for p in train if p in second.detected}, set(range(25)))


class ShrinkTest(unittest.TestCase):
    def test_points_stay_on_the_same_place(self):
        points = np.array([[60.0, 80], [130, 82], [95, 110], [70, 150], [122, 148]])
        yy, xx = np.mgrid[0:301, 0:203]
        face = {"box": np.array([40.0, 50, 150, 180]), "landmarks": points}
        for size in (64, 32, 24, 16):
            for x, y in points:
                spot = np.exp(-((xx - x) ** 2 + (yy - y) ** 2) / (2 * 9.0**2)) * 255
                small, moved = shrink(np.repeat(spot[..., None], 3, 2).astype(np.uint8), face, size)
                weight = small[..., 0].astype(float)
                sy, sx = np.mgrid[0 : small.shape[0], 0 : small.shape[1]]
                centre = np.array([(sx * weight).sum(), (sy * weight).sum()]) / weight.sum()
                nearest = np.linalg.norm(moved["landmarks"] - centre, axis=1).min()
                self.assertLess(nearest, 0.15)
            box = moved["box"]
            self.assertAlmostEqual(max(box[2] - box[0], box[3] - box[1]), size, delta=0.5)
        self.assertIsNone(shrink(np.zeros((301, 203, 3), np.uint8), face, 131))

    def test_square_crop_of_a_shrunken_photo_is_not_shifted(self):
        """A white square in the middle of the face box must stay in the middle of the crop."""
        g, shifts = np.random.default_rng(0), []
        for _ in range(200):
            x, y, half = *g.integers(150, 250, 2), 40
            image = np.zeros((400, 400, 3), np.uint8)
            image[y - half : y + half, x - half : x + half] = 255
            box = np.array([x - 2 * half, y - 2 * half, x + 2 * half, y + 2 * half], float)
            small, moved = shrink(image, {"box": box, "landmarks": np.zeros((5, 2))}, 16)
            crop = make_crops(small, moved | {"landmarks": np.array(CROPS["lvface_112"]["template"])}, CROPS)["vggface2_224"][..., 0].astype(float)
            grid = np.arange(224)
            shifts.append([(crop.sum(k) * grid).sum() / crop.sum() - 111.5 for k in (0, 1)])
        self.assertLess(np.abs(np.mean(shifts, 0)).max() * 21 / 224, 0.1)  # In pixels of the shrunken photo.


@unittest.skipUnless(torch.cuda.is_available() and (PRACTICE / "photos.csv").exists(), "needs a GPU and the practice photos")
class RealBackboneTest(unittest.TestCase):
    def test_one_step_changes_every_trainable_tensor_and_no_other(self):
        photos = open_photos("practice")
        wrong = {p: (label + 7) % 25 for p, label in photos.label.items()}  # Wrong labels, so that there is something to learn.
        for name, count in (("senet50", 16_521_600), ("lvface_b", 15_754_240)):
            with self.subTest(name):
                trainer = Trainer(BACKBONES[name], photos, CONFIG)
                self.assertEqual(sum(p.numel() for p in trainer.late.values()), count)
                before = {k: v.detach().cpu().clone() for k, v in trainer.model.state_dict().items()}
                one_batch = [p for p in sorted(photos.detected) if p.endswith("P11")]
                trainer.photos = copy.copy(photos)
                trainer.first_head = lambda train, labels: torch.eye(25, BACKBONES[name].size, device="cuda")
                trainer.train("fine_tuned", CONFIG["modes"]["fine_tuned"][0], one_batch[:16], wrong, 42, [1])
                changed = {k for k, v in trainer.model.state_dict().items() if not torch.equal(before[k], v.cpu())}
                self.assertEqual(changed, set(trainer.late))


if __name__ == "__main__":
    unittest.main()
