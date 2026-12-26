"""Check a finished run without looking at accuracy, and record the SHA-256 of its files.

    python scripts/record_run.py students senet50     writes results/predictions_senet50.json, to be committed at once

It checks that each photo appears once per condition and that no score is missing or infinite. It shows counts only.
"""

import hashlib
import json
import sys
from pathlib import Path

import yaml

sys.path[:0] = [str(Path(__file__).resolve().parents[1] / "src"), str(Path(__file__).resolve().parent)]
from attendance.dataset import open_photos
from attendance.experiment import Experiment, check_predictions, read_scores
from attendance.photos import ROOT, WORK, run_safely
from attendance.splits import FOLDS
from run_experiment import code_digest, record_file


def main():
    name, model = sys.argv[1:3]
    photos = open_photos(name)
    digest = code_digest(photos)
    folder = WORK / "runs" / name / (model if name != "practice" else f"{model}_{digest[:12]}")
    run = json.loads((folder / "run.json").read_text("utf-8"))
    if run["code_sha256"] != digest:
        raise ValueError("the code or settings changed since this run")
    config = yaml.safe_load((ROOT / "configs/experiment.yaml").read_text("utf-8"))
    trainer = type("NoModel", (), {"photos": photos, "config": config})()  # Counting needs no model.
    counts = {}
    for condition, wanted in Experiment(trainer, folder, None).expected().items():
        predictions = read_scores(folder / "predictions" / f"{condition}.csv")
        lines = len((folder / "predictions" / f"{condition}.csv").read_text("utf-8").splitlines()) - 1
        check_predictions(condition, predictions, wanted, len(photos.people))
        if lines != len(predictions):
            raise ValueError(f"{condition}: a photo appears more than once")
        counts[condition] = lines
    files = sorted(f for part in ("choices", "predictions", "models", "selection") for f in (folder / part).glob("*.*"))
    expected = {"choices": FOLDS, "predictions": len(counts), "models": 2 * FOLDS,
                "selection": FOLDS * (FOLDS - 1) * sum(len(s) for s in config["modes"].values())}
    found = {part: sum(f.parent.name == part for f in files) for part in expected}
    if found != expected:
        raise ValueError(f"files are missing or unexpected: {found} instead of {expected}")
    report = {**run, "scores": "not calculated; hidden until phase 5", "people": len(photos.people), "photos_per_condition": counts, "files": found,
              "sha256": {f.relative_to(folder).as_posix(): hashlib.sha256(f.read_bytes()).hexdigest() for f in files}}
    if name != "practice":
        target = ROOT / record_file(name, model)
        if target.exists() and json.loads(target.read_text("utf-8")) != report:
            raise ValueError("this run was recorded before with other files")
        target.write_text(json.dumps(report, indent=2) + "\n", "utf-8", newline="\n")
    print(json.dumps({k: v for k, v in report.items() if k != "sha256"}, indent=1), f"\n{len(report['sha256'])} files recorded")
    return 0


if __name__ == "__main__":
    sys.exit(run_safely(main))
