"""Run the evaluation plan for one model on one set of photos, and save everything outside the repository.

    selection/   scores of validation photos at each saved epoch, one file per training run
    choices/     chosen settings and mode per test fold, with the validation totals
    parts/       test scores per fold
    predictions/ one file per condition: every photo once, with the score of every person
    models/      trained weights of the main seed
    losses/      training loss per epoch

Every file is written completely or not at all, and a finished file is never written again, so an interrupted
run continues where it stopped. For student photos nothing is shown that could reveal a score or a choice:
progress lines only count finished runs, and the losses of final runs are not printed.
"""

import csv
import io
import json
import math
import os
import secrets
import time

import cv2
import numpy as np
import torch

from attendance.faces import make_crops
from attendance.scoring import top_people
from attendance.splits import FOLDS, inner_splits, outer_split


def write_whole(path, data):
    """Write a file completely or not at all."""
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".part")
    with open(temporary, "wb") as stream:
        stream.write(data)
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(temporary, path)


def write_scores(path, people, photos, scores):
    text = io.StringIO()
    writer = csv.writer(text, lineterminator="\n")
    writer.writerow(["photo_id", *people])
    writer.writerows([photo, *(format(float(v), ".9g") for v in row)] for photo, row in zip(photos, scores))
    write_whole(path, text.getvalue().encode())


def read_scores(path):
    with open(path, newline="", encoding="utf-8") as stream:
        rows = list(csv.reader(stream))
    return {row[0]: [float(v) for v in row[1:]] for row in rows[1:]}


def choose(totals, epochs):
    """Pick one setting per mode, then the mode, from validation totals.

    `totals` is {mode: [{epoch: correct answers} for each setting, from the lowest learning rate up]}. The highest total
    wins. Ties go to fewer epochs, then to the lower learning rate, and between modes to frozen.
    """
    best = {}
    for mode, settings in totals.items():
        options = [(-by_epoch[e], e, n) for n, by_epoch in enumerate(settings) for e in epochs]
        total, epoch, number = min(options)
        best[mode] = {"setting": number, "epochs": epoch, "total": -total}
    mode = "fine_tuned" if best["fine_tuned"]["total"] > best["frozen"]["total"] else "frozen"
    return {"mode": mode, "frozen": best["frozen"], "fine_tuned": best["fine_tuned"]}


def shrink(image, face, size):
    """Shrink a photo until the longer side of the face box is `size` pixels. None if the face is already smaller."""
    x0, y0, x1, y1 = face["box"]
    longer = max(x1 - x0, y1 - y0)
    if longer < size:
        return None
    height, width = image.shape[:2]
    new = max(1, round(width * size / longer)), max(1, round(height * size / longer))
    ratio = np.array([new[0] / width, new[1] / height])
    small = cv2.resize(image, new, interpolation=cv2.INTER_AREA)
    # square_crop cuts along pixel edges, so the box moves as edges. Landmarks are positions of pixel centres.
    return small, {"box": (np.reshape(face["box"], (2, 2)) * ratio).ravel(), "landmarks": (face["landmarks"] + 0.5) * ratio - 0.5}


class Experiment:
    def __init__(self, trainer, folder, crop_settings, labels=None, log=print):
        self.trainer, self.photos, self.config = trainer, trainer.photos, trainer.config
        self.folder, self.crop_settings, self.log = folder, crop_settings, log
        self.labels = labels or (lambda fold: self.photos.label)  # Training labels, replaced in the shuffled-label check.
        self.epochs, self.modes, self.seeds = self.config["epochs"], self.config["modes"], self.config["seeds"]
        for settings in self.modes.values():
            rates = [(s["backbone_lr"] or 0, s["head_lr"]) for s in settings]
            if rates != sorted(rates):
                raise ValueError("settings must be listed from the lowest learning rate up, because ties depend on it")

    def path(self, *parts):
        return self.folder.joinpath(*parts)

    def save_losses(self, name, losses):
        write_whole(self.path("losses", f"{name}.json"), json.dumps(losses).encode())

    # 1. Validation inside the training folds

    def validate(self):
        runs = [(t, v, train, held, mode, n) for t in range(1, FOLDS + 1)
                for v, train, held in inner_splits(self.photos.rows, t, self.photos.detected)
                for mode, settings in self.modes.items() for n in range(len(settings))]
        for number, (t, v, train, held, mode, n) in enumerate(runs, 1):
            name = f"test{t}_val{v}_{mode}_{n}"
            if self.path("selection", f"{name}.csv").exists():
                continue
            started, found = time.time(), {}

            def keep(epoch, head):
                photos, scores = self.trainer.predict(mode, held, head)
                found.update({f"{epoch}:{p}": s.tolist() for p, s in zip(photos, scores)})

            losses = self.trainer.train(mode, self.modes[mode][n], train, self.labels(t), self.seeds["main"], self.epochs, keep)
            self.save_losses(name, losses)
            write_scores(self.path("selection", f"{name}.csv"), self.photos.people, list(found), found.values())
            self.log(f"validation run {number} of {len(runs)}: loss {losses[0]:.2e} to {losses[-1]:.2e}, {time.time() - started:.0f} s")

    def choose_all(self):
        """Save the chosen settings of every test fold. The totals are saved with them and never shown."""
        for t in range(1, FOLDS + 1):
            path = self.path("choices", f"test{t}.json")
            if path.exists():
                continue
            truth, totals = self.labels(t), {}
            for mode, settings in self.modes.items():
                totals[mode] = [dict.fromkeys(self.epochs, 0) for _ in settings]
                for v, _, _ in inner_splits(self.photos.rows, t, self.photos.detected):
                    for n in range(len(settings)):
                        for key, guess in top_people(read_scores(self.path("selection", f"test{t}_val{v}_{mode}_{n}.csv"))).items():
                            epoch, photo = key.split(":")
                            totals[mode][n][int(epoch)] += guess == truth[photo]
            # The random salt keeps anyone from guessing the choice from the published SHA-256.
            choice = choose(totals, self.epochs) | {"totals": totals, "salt": secrets.token_hex(32)}
            write_whole(path, json.dumps(choice).encode())
        self.log(f"choices saved for {FOLDS} test folds")

    def choice(self, t):
        return json.loads(self.path("choices", f"test{t}.json").read_text("utf-8"))

    # 2. Final training and test predictions

    def need_choices(self):
        if not all(self.path("choices", f"test{t}.json").exists() for t in range(1, FOLDS + 1)):
            raise ValueError("all choices must be saved before any test prediction is made")

    def test(self, seeds=None):
        self.need_choices()
        seeds = seeds or [self.seeds["main"], *self.seeds["extra"]]
        runs = [(t, mode, seed) for seed in seeds for mode in self.modes for t in range(1, FOLDS + 1)]
        for number, (t, mode, seed) in enumerate(runs, 1):
            condition = f"{mode}_seed{seed}"
            part = self.path("parts", condition, f"test{t}.csv")
            if part.exists():
                continue
            chosen = self.choice(t)[mode]
            train, held = outer_split(self.photos.rows, t)
            result = {}

            def keep(epoch, head):
                if epoch != chosen["epochs"]:
                    return
                result["test"] = self.trainer.predict(mode, held, head)
                result["model"] = {"head": head.cpu().clone(), "mode": mode,
                                   "late": {k: p.detach().cpu().clone() for k, p in self.trainer.late.items()}}

            # Always trains for the longest time and keeps the chosen epoch, so that the duration reveals nothing.
            losses = self.trainer.train(mode, self.modes[mode][chosen["setting"]], train, self.labels(t), seed, self.epochs, keep)
            self.save_losses(f"final_{condition}_test{t}", losses)
            if seed == self.seeds["main"]:
                data = io.BytesIO()
                torch.save(result["model"], data)
                write_whole(self.path("models", f"{mode}_test{t}.pt"), data.getvalue())
            photos, scores = result["test"]
            write_scores(part, self.photos.people, photos, scores)
            self.log(f"final run {number} of {len(runs)} saved")

    def without_training(self):
        self.need_choices()
        for t in range(1, FOLDS + 1):
            part = self.path("parts", "no_training", f"test{t}.csv")
            if not part.exists():
                train, held = outer_split(self.photos.rows, t)
                head = self.trainer.first_head([p for p in train if p in self.photos.detected], self.labels(t))
                write_scores(part, self.photos.people, *self.trainer.predict("frozen", held, head))
        self.log("predictions without training saved")

    def load(self, t, mode):
        """Put the saved main-seed model of one test fold into the trainer and return its head."""
        state = torch.load(self.path("models", f"{mode}_test{t}.pt"), weights_only=True)
        if state["mode"] != mode:
            raise ValueError("the saved model has another mode")
        self.trainer.load_late(state["late"])
        return state["head"].to(self.trainer.device)

    def smaller_faces(self):
        self.need_choices()
        for t in range(1, FOLDS + 1):
            held = [p for p in outer_split(self.photos.rows, t)[1] if p in self.photos.detected]
            todo = [s for s in self.config["smaller_faces"] if not self.path("parts", f"face{s}px", f"test{t}.csv").exists()]
            if not todo:
                continue
            mode = self.choice(t)["mode"]
            head = self.load(t, mode)
            for size in todo:
                small = {p: shrink(self.photos.original(p), self.photos.faces[p], size) for p in held}
                kept = [p for p in held if small[p]]
                images = [make_crops(*small[p], self.crop_settings)[self.trainer.backbone.crop] for p in kept]
                photos, scores = self.trainer.predict(mode, kept, head, images)
                write_scores(self.path("parts", f"face{size}px", f"test{t}.csv"), self.photos.people, photos, scores)
        self.log("predictions on smaller faces saved")

    # 3. One file per condition, checked without looking at accuracy

    def expected(self):
        """{condition: photos that must have a prediction}"""
        detected = self.photos.detected
        longer = {p: max(f["box"][2] - f["box"][0], f["box"][3] - f["box"][1]) for p, f in self.photos.faces.items()}
        return {**{f"{mode}_seed{s}": detected for s in [self.seeds["main"], *self.seeds["extra"]] for mode in self.modes},
                "no_training": detected,
                **{f"face{s}px": {p for p in detected if longer[p] >= s} for s in self.config["smaller_faces"]}}

    def combine(self):
        counts = {}
        for condition, wanted in self.expected().items():
            merged = {}
            for t in range(1, FOLDS + 1):
                part, held = read_scores(self.path("parts", condition, f"test{t}.csv")), set(outer_split(self.photos.rows, t)[1])
                if merged.keys() & part.keys() or not part.keys() <= held:
                    raise ValueError(f"{condition}: a photo is predicted twice or in the wrong fold")
                merged |= part
            check_predictions(condition, merged, wanted, len(self.photos.people))
            path = self.path("predictions", f"{condition}.csv")
            if not path.exists():
                write_scores(path, self.photos.people, sorted(merged), [merged[p] for p in sorted(merged)])
            if read_scores(path) != merged:
                raise ValueError(f"{condition}: the combined file differs from its parts")
            counts[condition] = len(merged)
        self.log(f"{len(counts)} prediction files are complete")
        return counts

    def run(self):
        self.validate()
        self.choose_all()
        self.test()
        self.without_training()
        self.smaller_faces()
        return self.combine()


def check_predictions(condition, predictions, wanted, people):
    if set(predictions) != set(wanted):
        raise ValueError(f"{condition}: photos are missing or unexpected")
    if any(len(row) != people or not all(math.isfinite(v) for v in row) for row in predictions.values()):
        raise ValueError(f"{condition}: scores are missing or not finite")
