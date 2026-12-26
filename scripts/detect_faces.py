"""Detect the face in every photo once, and save both crops outside the repository.

Writes private/detections.csv and, in ATTENDANCE_WORK, crops/v1/<crop type>/<photo ID>.png.
Prints counts only. Refuses to run again unless every setting is unchanged.
"""

import hashlib
import json
import sys
from collections import Counter
from pathlib import Path

import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from attendance.faces import build_detector, detect, make_crops
from attendance.photos import PRIVATE, ROOT, WORK, load_photo_map, read_rgb, run_safely, write_csv, write_rgb


COLUMNS = ["photo_id", "student_id", "faces_found", "image_width", "image_height", "x1", "y1", "x2", "y2", "score",
           "landmarks", "other_boxes"]


def process(photos, read, settings, crops):
    """Detect once per photo, save both crops of the chosen face, and return one row per photo."""
    detector = build_detector(settings["detector"])
    rows = []
    for photo in photos:
        image = read(photo)
        faces = detect(detector, image)
        row = {"photo_id": photo["photo_id"], "student_id": photo["student_id"], "faces_found": len(faces),
               "image_width": image.shape[1], "image_height": image.shape[0]}
        if faces:
            face = faces[0]
            row |= dict(zip(("x1", "y1", "x2", "y2"), (round(v, 2) for v in face["box"]))) | {
                "score": round(face["score"], 5),
                "landmarks": json.dumps(face["landmarks"].round(2).tolist()),
                "other_boxes": json.dumps([f["box"].round(1).tolist() for f in faces[1:]]),
            }
            for kind, crop in make_crops(image, face, settings["crops"]).items():
                write_rgb(crops / kind / f"{photo['photo_id']}.png", crop)
        rows.append(row)
    return [{c: r.get(c, "") for c in COLUMNS} for r in rows]


def main():
    config_file = ROOT / "configs/detection.yaml"
    settings = yaml.safe_load(config_file.read_text("utf-8"))
    digest = hashlib.sha256(json.dumps(settings, sort_keys=True).encode()).hexdigest()
    crops, record = WORK / "crops/v1", WORK / "crops/v1/settings.sha256"
    if record.exists() and record.read_text() != digest:
        print("FAILED the settings differ from those used for the saved crops")
        return 1
    crops.mkdir(parents=True, exist_ok=True)
    record.write_text(digest)

    rows = process(load_photo_map(), read_rgb, settings, crops)
    write_csv(PRIVATE / "detections.csv", rows, COLUMNS)
    found = Counter(r["faces_found"] for r in rows)
    print(f"{len(rows)} photos. Faces found per photo: {dict(sorted(found.items()))}. No face: {found[0]}")
    return 0


if __name__ == "__main__":
    sys.exit(run_safely(main))
