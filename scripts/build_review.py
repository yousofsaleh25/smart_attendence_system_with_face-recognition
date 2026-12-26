"""Build the local page on which a person checks duplicates, chosen faces and folders.

Writes private/review/index.html. The pictures go to ATTENDANCE_WORK/review/v1, outside OneDrive.
The page works without internet, shows IDs instead of names, and has a content policy that blocks its own
network requests. That policy does not control browser extensions or built-in assistants.
"""

import hashlib
import json
import sys
from itertools import groupby
from pathlib import Path

import cv2

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from attendance.photos import PRIVATE, ROOT, WORK, load_photo_map, read_csv, read_rgb, run_safely, write_rgb

PAIRS_SHOWN = 100  # Pairs of any two students. All pairs within one student are also shown in part 2.


def picture(image, boxes, longest):
    """Shrink a photo and draw its boxes: the chosen face first, then the others."""
    scale = min(1, longest / max(image.shape[:2]))
    out = cv2.resize(image, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA) if scale < 1 else image.copy()
    for number, box in reversed(list(enumerate(boxes))):
        x0, y0, x1, y1 = (round(v * scale) for v in box)
        cv2.rectangle(out, (x0, y0), (x1, y1), (255, 140, 0) if number else (0, 200, 60), 2 if number else 5)
    return out


def build(photos, detections, pairs, images, page, read):
    found = {d["photo_id"]: d for d in detections}
    for photo in photos:
        d, image = found[photo["photo_id"]], read(photo)
        boxes = []
        if int(d["faces_found"]):
            boxes = [[float(d[k]) for k in ("x1", "y1", "x2", "y2")], *json.loads(d["other_boxes"])]
        write_rgb(images / "plain" / f"{photo['photo_id']}.jpg", picture(image, [], 900))
        write_rgb(images / "boxed" / f"{photo['photo_id']}.jpg", picture(image, boxes, 900))
    data = {
        "images": images.resolve().as_uri(),
        "pairs": [[p["photo_a"], p["photo_b"]] for p in pairs],
        "students": [{"id": student, "photos": [{"id": p["photo_id"], "faces": int(found[p["photo_id"]]["faces_found"])}
                                                for p in group]}
                     for student, group in groupby(photos, key=lambda p: p["student_id"])],
    }
    data["page_id"] = hashlib.sha256(json.dumps([data, detections], sort_keys=True).encode()).hexdigest()[:12]
    template = (ROOT / "scripts/review_page.html").read_text("utf-8")
    page.parent.mkdir(parents=True, exist_ok=True)
    page.write_text(template.replace("/*DATA*/null", json.dumps(data)), "utf-8")
    return data


def main():
    photos = load_photo_map()
    pairs = read_csv(PRIVATE / "pairs.csv")[:PAIRS_SHOWN]
    data = build(photos, read_csv(PRIVATE / "detections.csv"), pairs, WORK / "review/v1",
                 PRIVATE / "review/index.html", read_rgb)
    print(f"Page {data['page_id']}: {len(pairs)} pairs, {len(data['students'])} students, {len(photos)} photos")
    return 0


if __name__ == "__main__":
    sys.exit(run_safely(main))
