"""Where the images of the two public datasets are, and how one saved detection becomes a face crop.

`root` is the folder of a dataset, or of an imitation with the same layout for tests:
    extracted/groundtruth/groundtruth/*.xml, extracted/<sequence>/<video>/<frame>.jpg, extracted/Still/<kind>/ID<person>.JPG
    index.csv with one row per Pgu-Face photo
    detections/<part>.csv, written by scripts/detect_public.py
"""

import json

import cv2
import numpy as np
import yaml

from attendance.faces import aligned_crop, square_crop
from attendance.photos import ROOT, WORK, read_csv
from publicsets.chokepoint import read_labels

ROOTS = {"pguface": WORK / "public/pguface", "chokepoint": WORK / "public/chokepoint",
         "practice_pguface": WORK / "practice/public_like/pguface", "practice_chokepoint": WORK / "practice/public_like/chokepoint"}
CROPS = yaml.safe_load((ROOT / "configs/detection.yaml").read_text("utf-8"))["crops"]
CONFIG = yaml.safe_load((ROOT / "configs/public.yaml").read_text("utf-8"))
COLUMNS = ["key", "faces_found", "width", "height", "x1", "y1", "x2", "y2", "score", "landmarks", "usable", "another_box_fits"]


def read_image(path):
    """RGB. OpenCV turns a photo upright if its file says that it was taken sideways."""
    image = cv2.imdecode(np.fromfile(path, np.uint8), cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError("an image cannot be read")
    return cv2.cvtColor(image, cv2.COLOR_BGR2RGB)


def labels(root):
    return read_labels(root / "extracted/groundtruth/groundtruth")


def items(root, part):
    """[(key, image file, labelled eyes or None)] of one part: photos, stills, portal1 or portal2."""
    if part == "photos":
        return [(r["photo_id"], root / "extracted" / r["path"], None) for r in read_csv(root / "index.csv")]
    if part == "stills":
        return [(f"{f.stem.removeprefix('ID')}_{f.parent.name}", f, None) for f in sorted((root / "extracted/Still").rglob("*.JPG"))]
    portal = part.removeprefix("portal")
    return [(f.key, root / "extracted" / f.video.split("_C")[0] / f.video / f"{f.number}.jpg", f.eyes)
            for p in labels(root) if p.portal == portal for f in p.frames]


def crop(kind, path, box, landmarks):
    settings, image = CROPS[kind], read_image(path)
    if kind == "vggface2_224":
        return square_crop(image, box, settings["box_scale"], settings["size"])
    return aligned_crop(image, landmarks, settings["template"], settings["size"])


class Faces:
    """The chosen face of every image of one part that has a usable face."""

    def __init__(self, root, part):
        self.rows = {r["key"]: r for r in read_csv(root / "detections" / f"{part}.csv")}
        self.paths = {key: path for key, path, _ in items(root, part)}
        if self.rows.keys() != self.paths.keys():
            raise ValueError(f"{part}: the saved detections do not fit the images")

    def __contains__(self, key):
        return self.rows[key]["usable"] == "yes"

    def crop(self, key, kind):
        row = self.rows[key]
        return crop(kind, self.paths[key], [float(row[k]) for k in ("x1", "y1", "x2", "y2")], json.loads(row["landmarks"]))
