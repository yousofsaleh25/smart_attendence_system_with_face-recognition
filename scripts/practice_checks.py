"""Run every bug check of docs/evaluation_plan.md on the public practice photos, for both models.

    python scripts/practice_checks.py run senet50      the complete pipeline, then with shuffled and with moved labels
    python scripts/practice_checks.py repeat senet50   part of it again in a new process, to compare the files
    python scripts/practice_checks.py epochs senet50   epochs saved from one run against separate runs
    python scripts/practice_checks.py report           all checks, into results/practice_checks.json

Scores on practice photos may be shown. The limits come from the plan and do not depend on any score.
"""

import copy
import json
import re
import shutil
import sys
import tempfile
import time
import unittest
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np
import torch
import yaml

sys.path[:0] = [str(Path(__file__).resolve().parents[1] / "src"), str(Path(__file__).resolve().parents[1] / "tests")]
from attendance.backbones import BACKBONES, BGR_MEANS
from attendance.dataset import PRACTICE, Photos, open_photos
from attendance.experiment import Experiment, read_scores, shrink
from attendance.faces import make_crops, similarity_transform
from attendance.photos import ROOT, WORK, run_safely, write_rgb
from attendance.scoring import score, top_people
from attendance.splits import FOLDS, inner_splits, outer_split
from run_experiment import code_digest, prepare

SHUFFLES = 5
CROPS = yaml.safe_load((ROOT / "configs/detection.yaml").read_text("utf-8"))["crops"]


def folder(photos, model):
    return WORK / "runs/practice" / f"{model}_{code_digest(photos)[:12]}"


# Runs

def shuffled(photos, number):
    """Shuffle the labels of the training photos of each test fold. Test photos keep their true labels."""

    def labels(t):
        train = sorted(outer_split(photos.rows, t)[0])
        for attempt in range(10_000):
            order = np.random.default_rng([number, t, attempt]).permutation(len(train))
            new = photos.label | {p: photos.label[train[k]] for p, k in zip(train, order)}
            # Every person needs a training photo in each inner turn, or no head can be made.
            if all(len({new[p] for p in ids if p in photos.detected}) == len(photos.people)
                   for _, ids, _ in inner_splits(photos.rows, t, photos.detected)):
                return new
        raise ValueError("no usable shuffle was found")

    return labels


def moved(photos):
    """Give each training photo the label of the photo before it in the list."""

    def labels(t):
        train = sorted(outer_split(photos.rows, t)[0])
        return photos.label | {p: photos.label[q] for p, q in zip(train, train[-1:] + train[:-1])}

    return labels


def experiment(trainer, base, name, labels=None):
    log = lambda line: print(f"{time.strftime('%H:%M:%S')} {name}: {line}", flush=True) if "validation" not in line else None
    return Experiment(trainer, base if name == "main" else base / name, CROPS, labels, log)


def run(model):
    trainer, _ = prepare("practice", model)
    base, whole, started = folder(trainer.photos, model), trainer.config, time.time()
    experiment(trainer, base, "main").run()
    print(f"the complete pipeline took {(time.time() - started) / 60:.1f} minutes", flush=True)
    trainer.config = copy.deepcopy(whole)
    trainer.config["seeds"]["extra"], trainer.config["smaller_faces"] = [], []
    for k in range(1, SHUFFLES + 1):
        experiment(trainer, base, f"shuffle{k}", shuffled(trainer.photos, k)).run()
    run_moved(trainer, base)
    print(f"everything took {(time.time() - started) / 60:.1f} minutes")
    return 0


def run_moved(trainer, base):
    """Final training with moved labels and the settings of the main run.

    Validation is not repeated, because moved labels can leave a person without a training photo in an inner turn.
    """
    again = experiment(trainer, base, "moved", moved(trainer.photos))
    copy_choices(base, again)
    again.test([again.seeds["main"]])


def moved_only(model):
    trainer, _ = prepare("practice", model)
    run_moved(trainer, folder(trainer.photos, model))
    return 0


def copy_choices(base, again):
    for t in range(1, FOLDS + 1):
        target = again.path("choices", f"test{t}.json")
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy(base / "choices" / f"test{t}.json", target)


def repeat(model):
    """In a new process: the validation of test fold 1 and the final seed-42 runs of every fold."""
    trainer, _ = prepare("practice", model)
    base = folder(trainer.photos, model)
    again = experiment(trainer, base, "repeat")
    copy_choices(base, again)
    again.test([again.seeds["main"]])
    held_back = {f"test{t}_val{v}_{mode}_{n}" for t in range(2, FOLDS + 1) for v in range(1, FOLDS + 1) for mode in again.modes for n in range(2)}
    for name in held_back:  # Marks the other folds as done, so that only fold 1 is validated.
        path = again.path("selection", f"{name}.csv")
        path.parent.mkdir(parents=True, exist_ok=True)
        path.touch()
    again.validate()
    for name in held_back:
        again.path("selection", f"{name}.csv").unlink()
    print("finished")
    return 0


def epochs(model):
    """One run saved at epochs 5, 10, 20 and 40 against four separate runs, for the highest rates of each mode."""
    trainer, _ = prepare("practice", model)
    train, held = outer_split(trainer.photos.rows, 1)
    equal = {}
    for mode, settings in trainer.config["modes"].items():
        def scores(chosen):
            found = {}
            trainer.train(mode, settings[-1], train, trainer.photos.label, 42, chosen,
                          lambda epoch, head: found.update({epoch: trainer.predict(mode, held, head)[1]}))
            return found
        together = scores(trainer.config["epochs"])
        equal[mode] = {e: bool(torch.equal(together[e], scores([e])[e])) for e in trainer.config["epochs"]}
    (folder(trainer.photos, model) / "epochs.json").write_text(json.dumps(equal), "utf-8")
    print(equal)
    return 0


# Direct checks of the input

def lvface_template():
    """The five points in LVFace's own alignment code, read from the pinned file."""
    source = (WORK / "repos/LVFace/onnx_ijbc.py").read_text("utf-8")
    block = source[source.index("SRC = np.array(") : source.index("SRC[:, 0] += 8.0")]
    return np.array([[float(a), float(b)] for a, b in re.findall(r"\[(\d+\.\d+), (\d+\.\d+)\]", block)], np.float32) + np.float32([8, 0])


def umeyama(source, target):
    """The similarity transform as scikit-image calculates it, which LVFace's code uses. Independent of our version."""
    a, b = source.mean(0), target.mean(0)
    u, s, v = np.linalg.svd((target - b).T @ (source - a) / len(source))
    sign = np.array([1, np.sign(np.linalg.det(u) * np.linalg.det(v))])
    turn = u @ np.diag(sign) @ v
    size = (s * sign).sum() / ((source - a) ** 2).sum(1).mean()
    return np.hstack([size * turn, (b - size * turn @ a)[:, None]])


def input_checks(model, swap=False, shift=0):
    """Send a drawn image with known colours and points through cropping, saving, loading and normalisation."""
    backbone, colour = BACKBONES[model], np.array([200, 60, 20])
    turn, template = np.deg2rad(8), lvface_template().astype(float)
    points = 1.8 * template @ np.array([[np.cos(turn), np.sin(turn)], [-np.sin(turn), np.cos(turn)]]) + [5, 40]
    image = np.full((400, 300, 3), colour, np.uint8)
    centre = points.mean(0)
    cv2.rectangle(image, tuple(int(v) for v in centre + [38, -8]), tuple(int(v) for v in centre + [52, 8]), (0, 0, 0), -1)
    for x, y in points:  # Dots at positions finer than one pixel.
        cv2.circle(image, (round(x * 16), round(y * 16)), 5 * 16, (255, 255, 255), -1, cv2.LINE_AA, 4)
    face = {"box": np.array([20.0, 60, 200, 270]), "landmarks": points}
    crop = make_crops(image, face, CROPS)[backbone.crop]
    if shift:
        crop = np.roll(crop, shift, axis=1)
    with tempfile.TemporaryDirectory() as temporary:
        write_rgb(Path(temporary) / backbone.crop / "T.png", crop)
        loaded = Photos.crop(SimpleNamespace(crops=Path(temporary)), "T", backbone.crop)
    tensor = backbone.prepare([loaded[..., ::-1] if swap else loaded])[0].numpy()

    if model == "senet50":
        side = round(1.3 * 210)
        left = np.round(np.array([110, 165]) - side / 2)
        wanted = (points - left + 0.5) * 224 / side - 0.5
        expected, low, high = colour[::-1] - BGR_MEANS, 0 - BGR_MEANS, 255 - BGR_MEANS
        white = (tensor + BGR_MEANS[:, None, None]).min(0) - colour.min()
    else:
        wanted = template
        expected, low, high = colour / 127.5 - 1, np.full(3, -1), np.full(3, 1)
        white = (tensor.min(0) + 1) * 127.5 - colour.min()
    white, (yy, xx) = np.clip(white, 0, None), np.mgrid[0 : white.shape[0], 0 : white.shape[1]]
    distance = 0.0
    for x, y in wanted:
        near = white * (np.hypot(xx - x, yy - y) < 9)
        distance = max(distance, float(np.hypot((xx * near).sum() / near.sum() - x, (yy * near).sum() / near.sum() - y)) if near.any() else 99.0)
    unit = 1 if model == "senet50" else 1 / 127.5
    return {"channel order": bool(np.abs(np.median(tensor, (1, 2)) - expected).max() < 1.5 * unit),
            "value range": bool(np.abs(tensor.min((1, 2)) - low).max() < 1.5 * unit and np.abs(tensor.max((1, 2)) - high).max() < 1.5 * unit),
            "crop position": distance < 0.5, "largest_point_error_in_pixels": round(distance, 3)}


def alignment_match(photos):
    """Our saved aligned crops against LVFace's own recipe, on every practice photo."""
    points, pixels = 0.0, 0.0
    for p, face in photos.faces.items():
        theirs = umeyama(face["landmarks"], lvface_template().astype(float))
        ours = similarity_transform(face["landmarks"], CROPS["lvface_112"]["template"])
        corners = np.array([[*q, 1] for q in face["landmarks"]])
        points = max(points, float(np.abs(corners @ (ours - theirs).T).max()))
        crop = cv2.warpAffine(photos.original(p), theirs, (112, 112), borderValue=0.0)
        pixels = max(pixels, float(np.abs(crop.astype(int) - photos.crop(p, "lvface_112")).mean()))
    return points, pixels


def small_face_shift(photos):
    """How far the face moves between a normal crop and one from the shrunken photo, in pixels of the shrunken photo.

    Model A's crop is a plain square, so the shift is calculated from the landmarks: {size: (mean shift, 95th percentile)}.
    Whole-pixel rounding of the square causes scatter, but no mean shift. Model B's is measured on the images, both
    blurred alike, by phase correlation.
    """
    window = cv2.createHanningWindow((112, 112), cv2.CV_64F)

    def place(points, box):
        side = max(1, round(1.3 * max(box[2] - box[0], box[3] - box[1])))
        left = np.round(np.array([box[0] + box[2], box[1] + box[3]]) / 2 - side / 2)
        return (points - left + 0.5) / side, side

    result = {}
    for size in (64, 32, 24, 16):
        shifts = {"senet50": [], "lvface_b": []}
        for p, face in photos.faces.items():
            done = shrink(photos.original(p), face, size)
            if done is None:
                continue
            (now, side), (before, _) = place(done[1]["landmarks"], done[1]["box"]), place(face["landmarks"], face["box"])
            shifts["senet50"].append((now - before).mean(0) * side)
            factor = float(np.hypot(*similarity_transform(done[1]["landmarks"], CROPS["lvface_112"]["template"])[:, 0]))
            grey = [cv2.GaussianBlur(cv2.cvtColor(i, cv2.COLOR_RGB2GRAY).astype(np.float64), (0, 0), 0.8 * factor)
                    for i in (photos.crop(p, "lvface_112"), make_crops(*done, CROPS)["lvface_112"])]
            shifts["lvface_b"].append(np.array(cv2.phaseCorrelate(*grey, window)[0]) / factor)
        for model, values in shifts.items():
            result[f"{model} {size}px"] = (round(float(np.abs(np.mean(values, 0)).max()), 3),
                                           round(float(np.percentile(np.hypot(*np.array(values).T), 95)), 3))
    return result


# Report

def accuracy(photos, path):
    return score(photos, read_scores(path))["accuracy_on_detected_faces"]


def report():
    photos, rows, extra = open_photos("practice"), [], {}

    def add(check, model, limit, result, passed):
        rows.append({"check": check, "model": model, "limit": limit, "result": result, "passed": bool(passed)})

    found = json.loads((PRACTICE / "prepare.json").read_text("utf-8"))
    add("face detection", "both", "no face in at most 5% of photos", f"{found['photos_without_a_face']} of {found['photos']}",
        found["photos_without_a_face"] <= 0.05 * found["photos"])
    for model in BACKBONES:
        base = folder(photos, model)
        main = {m: accuracy(photos, base / "predictions" / f"{m}_seed42.csv") for m in ("frozen", "fine_tuned")}
        for mode, value in main.items():
            add(f"correct labels, {mode}", model, "at least 90%", f"{value:.1%}", value >= 0.9)
            values = [accuracy(photos, base / f"shuffle{k}" / "predictions" / f"{mode}_seed42.csv") for k in range(1, SHUFFLES + 1)]
            add(f"shuffled labels, {mode}", model, "mean at most 8%", f"{np.mean(values):.1%} ({', '.join(f'{v:.1%}' for v in values)})", np.mean(values) <= 0.08)
        add("fine-tuned against frozen", model, "at most 10 points lower", f"{100 * (main['fine_tuned'] - main['frozen']):+.1f} points",
            main["fine_tuned"] >= main["frozen"] - 0.1)

        trainer, _ = prepare("practice", model)
        index, embeddings = trainer.plain()
        unit = torch.nn.functional.normalize(embeddings)
        label = torch.tensor([photos.label[p] for p in index], device=unit.device)
        same, self_pair = label[:, None] == label[None], torch.eye(len(label), dtype=torch.bool, device=unit.device)
        alike, unlike = float((unit @ unit.T)[same & ~self_pair].mean()), float((unit @ unit.T)[~same].mean())
        add("similarity before training", model, "same person above different people", f"{alike:.3f} against {unlike:.3f}", alike > unlike)

        step = json.loads((ROOT / "results/model_b_choice.json").read_text("utf-8"))["one_training_step"][model]
        add("layers that train and layers that do not", model, "all trainable tensors change, no frozen one",
            "; ".join(f"{k}: {v['of_these_changed']} of {v['tensors_meant_to_train']}, {v['of_these_changed_by_mistake']} by mistake"
                      for k, v in step.items() if isinstance(v, dict)), step["passed"])
        for mode in ("frozen", "fine_tuned"):
            for name, where in (("correct", base), ("shuffled", base / "shuffle1")):
                losses = [json.loads((where / "losses" / f"final_{mode}_seed42_test{t}.json").read_text()) for t in range(1, FOLDS + 1)]
                first, last = np.mean([v[0] for v in losses]), np.mean([v[-1] for v in losses])
                add(f"loss falls, {name} labels, {mode}", model, "mean of last epoch below first",
                    f"{first:.2e} to {last:.2e}; fell in {sum(v[-1] < v[0] for v in losses)} of {FOLDS} runs", last < first)

        again = base / "repeat"
        files = [f.relative_to(again) for part in ("parts", "selection", "losses") for f in sorted((again / part).rglob("*.*"))]
        equal = sum((again / f).read_bytes() == (base / f).read_bytes() for f in files)
        add("same seed twice, in a new process", model, "identical files", f"{equal} of {len(files)} identical", files and equal == len(files))

        saved = json.loads((base / "epochs.json").read_text("utf-8"))
        same_epochs = [v for mode in saved.values() for v in mode.values()]
        add("epochs saved from one run against separate runs", model, "identical scores", f"{sum(same_epochs)} of {len(same_epochs)} identical",
            all(same_epochs))

        good = input_checks(model)
        for check in ("channel order", "value range", "crop position"):
            add(f"drawn image: {check}", model, "as calculated by hand" + (", within 0.5 pixels" if check == "crop position" else ""),
                f"{good['largest_point_error_in_pixels']} pixels" if check == "crop position" else "matches" if good[check] else "differs", good[check])
        swapped, shifted = input_checks(model, swap=True), input_checks(model, shift=4)
        add("fault on purpose: swapped channels", model, "noticed", "noticed" if not swapped["channel order"] else "missed", not swapped["channel order"])
        add("fault on purpose: crop shifted by 4 pixels", model, "noticed", f"{shifted['largest_point_error_in_pixels']} pixels", not shifted["crop position"])
        original = {p: c for p, c in trainer.crops.items()}
        for fault, change in (("none", lambda c: c), ("swapped channels", lambda c: c[..., ::-1]), ("shifted crop", lambda c: np.roll(c, 4, 1))):
            trainer.crops, trainer._plain, guesses = {p: change(c) for p, c in original.items()}, None, {}
            for t in range(1, FOLDS + 1):
                train, held = outer_split(photos.rows, t)
                guesses |= {p: s.tolist() for p, s in zip(*trainer.predict("frozen", held, trainer.first_head(train, photos.label)))}
            extra[f"{model}, no training, {fault}"] = round(score(photos, guesses)["accuracy_on_detected_faces"], 4)

        predictions = read_scores(base / "predictions" / "frozen_seed42.csv")
        untrained = top_people(read_scores(base / "predictions" / "no_training.csv"))
        for mode in ("frozen", "fine_tuned"):
            trained = top_people(read_scores(base / "predictions" / f"{mode}_seed42.csv"))
            extra[f"{model}, {mode}, predictions that differ from no training"] = f"{sum(trained[p] != untrained[p] for p in untrained)} of {len(untrained)}"
        by_person = {p: s[-1:] + s[:-1] for p, s in predictions.items()}
        value = score(photos, by_person)["accuracy_on_detected_faces"]
        add("fault on purpose: labels moved by one person", model, "noticed: accuracy below 90%", f"{value:.1%}", value < 0.9)
        for mode in ("frozen", "fine_tuned"):
            files = [base / "moved" / "parts" / f"{mode}_seed42" / f"test{t}.csv" for t in range(1, FOLDS + 1)]
            guesses = {photo: row for f in files for photo, row in read_scores(f).items()}
            extra[f"{model}, {mode}, training labels moved by one photo"] = round(score(photos, guesses)["accuracy_on_detected_faces"], 4)
        extra[f"{model}, smaller faces"] = {s: round(sum(max(range(25), key=v.__getitem__) == photos.label[p] for p, v in r.items()) / len(r), 4)
                                            for s in (64, 32, 24, 16) for r in [read_scores(base / "predictions" / f"face{s}px.csv")]}
        del trainer
        torch.cuda.empty_cache()

    named = lambda labels: all(photos.people[labels[p]] == p.split("_")[0] for p in photos.label)
    add("every label matches the person in the photo ID", "both", "all", "all" if named(photos.label) else "not all", named(photos.label))
    add("fault on purpose: training labels moved by one photo", "both", "noticed by the check above",
        "missed" if named(moved(photos)(1)) else "noticed", not named(moved(photos)(1)))
    points, pixels = alignment_match(photos)
    add("match with LVFace's own alignment, all photos", "lvface_b", "points within 0.02 pixels, mean pixel value within 0.5",
        f"{points:.4f} pixels, {pixels:.3f}", points < 0.02 and pixels < 0.5)
    shifts = small_face_shift(photos)
    add("smaller faces land on the same points", "both", "mean shift below 0.1 pixels of the shrunken photo, 95% of photos below 1",
        shifts, all(mean < 0.1 and most < 1 for mean, most in shifts.values()))
    import test_pipeline
    tests = unittest.TestSuite(unittest.defaultTestLoader.loadTestsFromTestCase(c) for c in (test_pipeline.ScoringTest, test_pipeline.ShrinkTest))
    outcome = unittest.TextTestRunner(stream=open(WORK / "tmp/report_tests.txt", "w")).run(tests)
    add("scores worked out by hand, with failed detections; shrunken points", "both", "equal", f"{outcome.testsRun} tests", outcome.wasSuccessful())

    result = {"photos": "public practice photos (FEI Face Database), not results of the study", "code_sha256": code_digest(photos),
              "passed": all(r["passed"] for r in rows), "checks": rows, "for information": extra}
    (ROOT / "results/practice_checks.json").write_text(json.dumps(result, indent=2) + "\n", "utf-8", newline="\n")
    for r in rows:
        print("ok    " if r["passed"] else "FAILED", r["model"], "|", r["check"], "|", r["limit"], "|", r["result"])
    print(json.dumps(extra, indent=1))
    return 0 if result["passed"] else 1


if __name__ == "__main__":
    sys.exit(run_safely({"run": lambda: run(sys.argv[2]), "repeat": lambda: repeat(sys.argv[2]),
                       "epochs": lambda: epochs(sys.argv[2]), "moved": lambda: moved_only(sys.argv[2]), "report": report}[sys.argv[1]]))
