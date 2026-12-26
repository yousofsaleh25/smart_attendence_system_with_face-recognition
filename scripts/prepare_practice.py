"""Prepare the public practice photos: choose them by the rule in docs/evaluation_plan.md, then detect and split.

Needs practice/download/originalimages_part1.zip in ATTENDANCE_WORK, from the FEI page named in the plan. Runs the
plan's checks on the numbering and stops if they fail. No recognition model is used here.
"""

import hashlib
import json
import sys
import zipfile
from collections import Counter

from pathlib import Path

import yaml

sys.path[:0] = [str(Path(__file__).resolve().parents[1] / "src"), str(Path(__file__).resolve().parent)]
from attendance.dataset import PRACTICE, open_photos
from attendance.photos import ROOT, run_safely, write_csv
from attendance.splits import FOLDS
from detect_faces import COLUMNS, process
from make_splits import build, write_public

ARCHIVE_SHA256 = "1d0b0ebe94278a5677edc450251f91450dadb821d9774edc111ad1be0e7475ed"
NUMBERS = [11, 12, 5, 6, 13]  # Photo numbers in order of preference.


def chosen():
    """People 1 to 25 by number: 15 with five photos, 8 with four and 2 with three. {practice ID: file name}"""
    files = {}
    for person in range(1, 26):
        for n in NUMBERS[: 5 if person <= 15 else 4 if person <= 23 else 3]:
            files[f"F{person:02d}_P{n:02d}"] = f"{person}-{n:02d}.jpg"
    return files


def nose_position(landmarks):
    """Where the nose lies between the eyes: 0 is the left eye in the image, 1 the right eye."""
    left, right, nose = landmarks[0], landmarks[1], landmarks[2]
    return float((nose - left) @ (right - left) / ((right - left) @ (right - left)))


def main():
    archive = PRACTICE / "download/originalimages_part1.zip"
    if hashlib.sha256(archive.read_bytes()).hexdigest() != ARCHIVE_SHA256:
        raise ValueError("the FEI archive is not the one recorded here")
    files = chosen()
    (PRACTICE / "images").mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(archive) as stream:
        for photo, name in files.items():
            (PRACTICE / "images" / f"{photo}.jpg").write_bytes(stream.read(name))

    settings = yaml.safe_load((ROOT / "configs/detection.yaml").read_text("utf-8"))
    status = {p: "ok" for p in files}
    write_public(PRACTICE / "photos.csv", build(status, []))
    write_public(PRACTICE / "status.csv", [{"photo_id": p, "status": "ok"} for p in files])
    photos = open_photos("practice")
    rows = process([{"photo_id": p, "student_id": p.split("_")[0]} for p in files],
                   lambda row: photos.original(row["photo_id"]), settings, PRACTICE / "crops")
    write_csv(PRACTICE / "detections.csv", rows, COLUMNS)
    status = {r["photo_id"]: "ok" if int(r["faces_found"]) else "no_face" for r in rows}
    write_public(PRACTICE / "photos.csv", build(status, []))
    write_public(PRACTICE / "status.csv", [{"photo_id": p, "status": s} for p, s in status.items()])

    photos = open_photos("practice")
    nose = {p: nose_position(f["landmarks"]) for p, f in photos.faces.items()}
    turned = sorted(p for p, v in nose.items() if not 0.25 <= v <= 0.75)
    by_number = {f"{n:02d}": [round(min(v), 2), round(sum(v) / len(v), 2), round(max(v), 2)]
                 for n in NUMBERS if (v := [x for p, x in nose.items() if p.endswith(f"P{n:02d}")])}
    missed = sum(s != "ok" for s in status.values())
    report = {
        "photos": len(files), "people": len(photos.people), "faces_found_per_photo": dict(Counter(r["faces_found"] for r in rows)),
        "photos_without_a_face": missed, "photos_with_nose_outside_25_to_75_percent": turned,
        "nose_position_by_photo_number_min_mean_max": by_number,
        "fold_sizes": [sum(int(r["fold"]) == f for r in photos.rows) for f in range(1, FOLDS + 1)],
        "checks": {
            "at most 5% of photos without a face": missed <= 0.05 * len(files),
            "at most 5% of photos with the nose outside the middle half": len(turned) <= 0.05 * len(files),
            "every photo 13 is frontal by the same rule": not any(p.endswith("P13") for p in turned),
        },
    }
    (PRACTICE / "prepare.json").write_text(json.dumps(report, indent=2), "utf-8")
    print(json.dumps(report, indent=1))
    return 0 if all(report["checks"].values()) else 1


if __name__ == "__main__":
    sys.exit(run_safely(main))
