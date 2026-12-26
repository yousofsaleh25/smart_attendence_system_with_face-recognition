"""In photos with several detected faces, is another face more like the student than the chosen one?

    python scripts/check_chosen_faces.py     writes results/chosen_faces.json

Descriptive, made after the scores were known. It changes no result. LVFace without training compares every detected
face with the mean embedding of the same student's other photos.

Rule, fixed before the first run: a photo is doubtful if another face is closer to the student than the chosen face, and
its similarity is at least the lowest value of the correctly recognised photos, calculated in the same way.
"""

import csv
import json
import sys
from pathlib import Path

import numpy as np
import torch
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from attendance.backbones import BACKBONES
from attendance.dataset import open_photos
from attendance.faces import build_detector, detect, make_crops
from attendance.photos import PRIVATE, ROOT, read_csv, run_safely
from attendance.repeatable import make_repeatable


def main():
    make_repeatable()
    photos, backbone = open_photos("students"), BACKBONES["lvface_b"]
    settings = yaml.safe_load((ROOT / "configs/detection.yaml").read_text("utf-8"))
    model = backbone.build()

    def embed(crops):
        with torch.no_grad():
            parts = [model(backbone.prepare(crops[i : i + 16]).cuda()) for i in range(0, len(crops), 16)]
        return torch.nn.functional.normalize(torch.cat(parts)).cpu().double().numpy()

    names = sorted(photos.detected)
    units = dict(zip(names, embed([photos.crop(p, backbone.crop) for p in names])))

    def others(photo):
        mean = np.mean([units[p] for p in names if photos.label[p] == photos.label[photo] and p != photo], 0)
        return mean / np.linalg.norm(mean)

    with open(ROOT / "results/per_photo.csv", newline="", encoding="utf-8") as stream:
        correct = [r["photo_id"] for r in csv.DictReader(stream) if r["B_no_training"] == r["student_id"]]
    usual = {p: float(units[p] @ others(p)) for p in correct}
    lowest = min(usual, key=usual.get)

    detector, rows = build_detector(settings["detector"]), []
    for record in read_csv(PRIVATE / "detections.csv"):
        if int(record["faces_found"]) < 2:
            continue
        photo = record["photo_id"]
        image = photos.original(photo)
        faces = detect(detector, image)
        if len(faces) != int(record["faces_found"]) or np.abs(faces[0]["box"] - photos.faces[photo]["box"]).max() > 0.01:
            raise ValueError(f"{photo}: the detector gives other faces than before")
        values = embed([make_crops(image, f, settings["crops"])[backbone.crop] for f in faces]) @ others(photo)
        sizes = [round(float(max(f["box"][2] - f["box"][0], f["box"][3] - f["box"][1]))) for f in faces]
        rest = [{"similarity": round(float(v), 4), "longer_side_px": s, "detector_score": round(f["score"], 4)}
                for v, s, f in zip(values[1:], sizes[1:], faces[1:])]
        doubtful = any(v > values[0] and v >= usual[lowest] for v in values[1:])
        rows.append({"photo_id": photo, "recognised_by_lvface": photo in correct, "chosen_face": {
            "similarity": round(float(values[0]), 4), "longer_side_px": sizes[0], "detector_score": round(faces[0]["score"], 4)}, "other_faces": rest, "doubtful": doubtful})
    report = {"what": "LVFace without training; similarity to the mean embedding of the student's other photos; descriptive, after scoring",
              "rule": "doubtful if another face is closer than the chosen face and at least as close as the lowest correctly recognised photo",
              "correctly_recognised_photos": len(correct), "lowest_similarity_of_these": {"photo_id": lowest, "similarity": round(usual[lowest], 4)},
              "median_similarity_of_these": round(float(np.median(list(usual.values()))), 4), "photos_with_several_faces": len(rows),
              "doubtful": [r["photo_id"] for r in rows if r["doubtful"]], "photos": rows}
    (ROOT / "results/chosen_faces.json").write_text(json.dumps(report, indent=2) + "\n", "utf-8", newline="\n")
    print({k: v for k, v in report.items() if k not in ("photos", "what", "rule")})
    for r in rows:
        print(r["photo_id"], "recognised" if r["recognised_by_lvface"] else "NOT recognised", "chosen", r["chosen_face"], "others", r["other_faces"], "DOUBTFUL" if r["doubtful"] else "")
    return 0


if __name__ == "__main__":
    sys.exit(run_safely(main))
