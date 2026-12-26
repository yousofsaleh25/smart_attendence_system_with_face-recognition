"""Score both models together, as docs/evaluation_plan.md says, from their saved predictions.

    python scripts/compare.py practice                      public practice photos, into results/practice/
    python scripts/compare.py students --score-students     phase 5 only, into results/
    python scripts/compare.py students_v2 --score-students  the corrected run, into files with _v2 in their names

On student photos it refuses to run unless --score-students is given, everything is committed and on the public
repository, both SHA-256 records are committed, both models ran with exactly this code, and every saved file
matches its record. The hidden-score protection in attendance/scoring.py stays as it is. Only this script can lift
it, for its own process, after those checks.
"""

import argparse
import csv
import hashlib
import io
import json
import subprocess
import sys
from pathlib import Path

import yaml

sys.path[:0] = [str(Path(__file__).resolve().parents[1] / "src"), str(Path(__file__).resolve().parent)]
from attendance.dataset import open_photos
from attendance.experiment import Experiment, check_predictions, read_scores, write_whole
from attendance.photos import ROOT, WORK, run_safely
from attendance.scoring import score, top_people
from attendance.splits import FOLDS, outer_split
from paired_stats import binomial_interval, bootstrap_interval, conclusion, draw_people, mcnemar
from run_experiment import code_digest, published_commit, record_file

MODELS = {"A": "senet50", "B": "lvface_b"}
DATA = {"students": "student photos",
        "students_v2": "student photos, corrected: a wrong face was chosen in S15_P5, so it is not used for training and is an error for both models"}
HASHED = ("choices", "predictions", "models", "selection")


# Protection of the student scores

class Released:
    """Photos whose scores may be calculated. Made only by release(), after every check has passed."""

    scores_hidden = False

    def __init__(self, photos):
        self.name, self.rows, self.people = photos.name, photos.rows, photos.people
        self.label, self.detected, self.faces = photos.label, photos.detected, photos.faces


def committed_record(name, model):
    done = subprocess.run(["git", "-C", str(ROOT), "show", f"HEAD:{record_file(name, model)}"], capture_output=True, text=True, encoding="utf-8")
    if done.returncode:
        raise ValueError(f"the SHA-256 record of {model} is not committed")
    return json.loads(done.stdout)


def release(photos, allowed):
    """Return photos that may be scored and the records, or stop with the reason."""
    if not allowed:
        raise ValueError("student photos are scored only with --score-students, in phase 5")
    published_commit()
    digest, records = code_digest(photos), {}
    for model in MODELS.values():
        record = records[model] = committed_record(photos.name, model)
        if record["photos"] != photos.name or record["model"] != model:
            raise ValueError(f"the record of {model} belongs to another run")
        if record["code_sha256"] != digest:
            raise ValueError(f"{model} ran with other code, settings or splits than these")
        folder = WORK / "runs" / photos.name / model
        found = {f.relative_to(folder).as_posix(): f for part in HASHED for f in (folder / part).rglob("*") if f.is_file()}
        if found.keys() != record["sha256"].keys():
            raise ValueError(f"files of {model} are missing or were added since they were recorded")
        for name, file in found.items():
            if hashlib.sha256(file.read_bytes()).hexdigest() != record["sha256"][name]:
                raise ValueError(f"a file of {model} changed since it was recorded")
    return Released(photos), records


# Reading one finished run

class Run:
    def __init__(self, folder, photos, config):
        self.photos = photos
        trainer = type("NoModel", (), {"photos": photos, "config": config})()  # Counting needs no model.
        self.predictions = {}
        for condition, wanted in Experiment(trainer, folder, None).expected().items():
            self.predictions[condition] = read_scores(folder / "predictions" / f"{condition}.csv")
            check_predictions(condition, self.predictions[condition], wanted, len(photos.people))
        self.choices = {t: json.loads((folder / "choices" / f"test{t}.json").read_text("utf-8")) for t in range(1, FOLDS + 1)}
        for seed in [config["seeds"]["main"], *config["seeds"]["extra"]]:
            self.predictions[f"chosen_seed{seed}"] = self.chosen(seed)

    def chosen(self, seed):
        """For each test fold, the predictions of the mode that was chosen for this fold."""
        joined = {}
        for t, choice in self.choices.items():
            source = self.predictions[f"{choice['mode']}_seed{seed}"]
            joined |= {p: source[p] for p in outer_split(self.photos.rows, t)[1] if p in source}
        return joined


# Calculations

def per_person(photos, right, only=None):
    """Number of right photos and of all photos for each person, in the order of photos.people."""
    chosen = photos.label if only is None else only
    gained, total = [0] * len(photos.people), [0] * len(photos.people)
    for p in chosen:
        gained[photos.label[p]] += p in right
        total[photos.label[p]] += 1
    return gained, total


def accuracy(photos, right, draws, only=None):
    gained, total = per_person(photos, right, only)
    return {"correct": sum(gained), "photos": sum(total), "accuracy": sum(gained) / sum(total),
            "bootstrap_95": bootstrap_interval(gained, total, draws), "exact_binomial_95": binomial_interval(sum(gained), sum(total))}


def right_photos(photos, predictions):
    return {p for p, guess in top_people(predictions).items() if guess == photos.label[p]}


def summary(photos, predictions, draws):
    whole = score(photos, predictions)  # Refuses hidden photos.
    result = accuracy(photos, right_photos(photos, predictions), draws)
    if result["correct"] != whole["correct"]:
        raise ValueError("two ways of counting correct photos disagree")
    result["no_errors"] = result["correct"] == result["photos"]  # Then the bootstrap interval has no width and means nothing.
    return result | {"accuracy_on_detected_faces": whole["accuracy_on_detected_faces"], "macro_f1": whole["macro_f1"]}


def paired(photos, right, draws, only=None):
    """B minus A on the same photos."""
    (a, total), (b, _) = (per_person(photos, right[m], only) for m in ("A", "B"))
    return {"difference_B_minus_A": (sum(b) - sum(a)) / sum(total), "bootstrap_95": bootstrap_interval([y - x for x, y in zip(a, b)], total, draws)}


def compare(photos, runs, config):
    seeds, draws = config["seeds"], draw_people(len(photos.people))
    main, extra = f"chosen_seed{seeds['main']}", [f"_seed{s}" for s in seeds["extra"]]
    right = {m: {c: right_photos(photos, p) for c, p in run.predictions.items()} for m, run in runs.items()}
    a, b = right["A"][main], right["B"][main]
    counts = {"both right": len(a & b), "only A right": len(a - b), "only B right": len(b - a), "both wrong": len(photos.label.keys() - a - b)}
    difference = paired(photos, {"A": a, "B": b}, draws)

    def smaller(size):
        condition = f"face{size}px"
        kept = set(runs["A"].predictions[condition])
        if kept != set(runs["B"].predictions[condition]):
            raise ValueError("the models have different photos at one size")
        entry = {"photos": len(kept)}
        for when, name in (("shrunken", condition), ("same photos before shrinking", main)):
            entry[when] = {m: accuracy(photos, right[m][name] & kept, draws, kept) for m in runs}
            entry[when]["B minus A"] = paired(photos, {m: right[m][name] & kept for m in runs}, draws, kept)
        return entry

    return {
        "usable_photos": len(photos.label), "people": len(photos.people), "photos_without_a_detected_face": len(photos.label) - len(photos.detected),
        "main_comparison": {
            "what": f"seed {seeds['main']}, each model in the mode chosen for each test fold by its own validation data",
            "A": summary(photos, runs["A"].predictions[main], draws), "B": summary(photos, runs["B"].predictions[main], draws),
            "counts": counts, "exact_mcnemar_p": mcnemar(counts["only A right"], counts["only B right"]), **difference,
            "conclusion": conclusion(counts["only A right"], counts["only B right"], difference["difference_B_minus_A"], difference["bootstrap_95"])},
        "descriptive_without_tests": {
            "model_and_mode": {f"{m} {mode}": summary(photos, run.predictions[f"{mode}_seed{seeds['main']}"], draws) for m, run in runs.items() for mode in config["modes"]},
            "all_seeds": {f"{m} {mode}": {s: summary(photos, run.predictions[f"{mode}_seed{s}"], draws) for s in [seeds["main"], *seeds["extra"]]}
                          for m, run in runs.items() for mode in ("chosen", *config["modes"])},
            "no_training": {**{m: summary(photos, run.predictions["no_training"], draws) for m, run in runs.items()},
                            "B minus A": paired(photos, {m: right[m]["no_training"] for m in runs}, draws)},
            "smaller_faces": {f"{size} pixels": smaller(size) for size in config["smaller_faces"]}},
        "chosen_settings": {m: {f"test fold {t}": {"mode": c["mode"], **{mode: config["modes"][mode][c[mode]["setting"]] | {
            "epochs": c[mode]["epochs"], "validation_correct": c[mode]["total"]} for mode in config["modes"]}} for t, c in run.choices.items()} for m, run in runs.items()},
    }


def tables(photos, runs):
    """One line per photo with every predicted person, and one line per person with the number of right photos."""
    named = [(f"{m}_{c}", top_people(p), p) for m, run in runs.items() for c, p in run.predictions.items()]
    fold = {r["photo_id"]: r["fold"] for r in photos.rows}
    by_photo = [["photo_id", "student_id", "fold", "face_detected", *(n for n, _, _ in named)]]
    for p in sorted(photos.label):
        by_photo.append([p, photos.people[photos.label[p]], fold[p], "yes" if p in photos.detected else "no",
                         *(photos.people[g[p]] if p in g else "" for _, g, _ in named)])
    by_person = [["student_id", "photos", *(n if "px" not in n else f"{n}{part}" for n, _, _ in named for part in (("",) if "px" not in n else ("", "_photos")))]]
    for k, person in enumerate(photos.people):
        mine, row = [p for p, label in photos.label.items() if label == k], []
        for name, guess, _ in named:
            row.append(sum(guess.get(p) == k for p in mine))
            if "px" in name:
                row.append(sum(p in guess for p in mine))
        by_person.append([person, len(mine), *row])
    return {"per_photo.csv": by_photo, "per_student.csv": by_person}


def write_results(folder, report, extra, version=""):
    write_whole(folder / f"comparison{version}.json", (json.dumps(report, indent=2) + "\n").encode())
    for name, rows in extra.items():
        text = io.StringIO()
        csv.writer(text, lineterminator="\n").writerows(rows)
        write_whole(folder / name.replace(".csv", f"{version}.csv"), text.getvalue().encode())


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("photos", choices=["practice", "students", "students_v2"])
    parser.add_argument("--score-students", action="store_true")
    parser.add_argument("--output", type=Path, help="another folder for the files, to compare two runs")
    args = parser.parse_args()
    photos = open_photos(args.photos)
    config = yaml.safe_load((ROOT / "configs/experiment.yaml").read_text("utf-8"))
    if args.photos != "practice":
        photos, records = release(photos, args.score_students)
        folders = {m: WORK / "runs" / photos.name / name for m, name in MODELS.items()}
        about = {"data": DATA[photos.name], "code_sha256": records["senet50"]["code_sha256"], "training_commits": {m: records[n]["commit"] for m, n in MODELS.items()}}
        costs = {m: {kind: json.loads((ROOT / f"results/{kind}_{n}.json").read_text("utf-8")) for kind in ("speed", "training_memory")} for m, n in MODELS.items()}
    else:
        digest = code_digest(photos)
        folders = {m: WORK / "runs/practice" / f"{name}_{digest[:12]}" for m, name in MODELS.items()}
        about, costs = {"data": "PRACTICE: public FEI photos. Not a result of this study.", "code_sha256": digest}, None
    runs = {m: Run(folder, photos, config) for m, folder in folders.items()}
    report = {**about, "models": MODELS, **compare(photos, runs, config), **({"speed_and_memory": costs} if costs else {})}
    output = args.output or ROOT / ("results/practice" if args.photos == "practice" else "results")
    write_results(output, report, tables(photos, runs), args.photos.removeprefix("students") if args.photos != "practice" else "")
    print(json.dumps({"data": report["data"], "main_comparison": report["main_comparison"]}, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(run_safely(main))
