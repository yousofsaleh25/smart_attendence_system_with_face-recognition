"""One interface to the two sets of photos: the students, whose scores are hidden, and the public practice photos.

Student IDs start with S and practice IDs with F. Whether scores may be shown follows from the IDs alone, so
no setting can switch the protection off.
"""

import json
from functools import cached_property

import cv2
import numpy as np

from attendance.photos import PRIVATE, ROOT, WORK, load_photo_map, read_csv, read_rgb

PRACTICE = WORK / "practice"
STUDENTS = {"students": "v1", "students_v2": "v2"}  # Version 2 differs in one status: a wrongly chosen face in S15_P5.


class Photos:
    def __init__(self, name, splits, status, detections, crops, read):
        self.name, self.crops, self._read = name, crops, read
        self.rows = sorted(read_csv(splits), key=lambda r: r["photo_id"])
        status = {r["photo_id"]: r["status"] for r in read_csv(status)}
        self.detected = {p for p, s in status.items() if s == "ok"}
        self.people = sorted({r["student_id"] for r in self.rows})
        self.label = {r["photo_id"]: self.people.index(r["student_id"]) for r in self.rows}
        self._detections = detections

    @property
    def scores_hidden(self):
        return any(not r["photo_id"].startswith("F") for r in self.rows)

    @cached_property
    def faces(self):
        """The chosen face of each detected photo: box and five landmarks."""
        return {r["photo_id"]: {"box": np.array([float(r[k]) for k in ("x1", "y1", "x2", "y2")]),
                                "landmarks": np.array(json.loads(r["landmarks"]))}
                for r in read_csv(self._detections) if r["photo_id"] in self.detected}

    def crop(self, photo, kind):
        image = cv2.imread(str(self.crops / kind / f"{photo}.png"), cv2.IMREAD_COLOR)
        if image is None:
            raise ValueError(f"the {kind} crop of {photo} is missing")
        return cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

    def original(self, photo):
        return self._read(photo)


def open_photos(name):
    if name in STUDENTS:
        where = {}

        def read(photo):
            where.update(where or {r["photo_id"]: r for r in load_photo_map()})
            return read_rgb(where[photo])

        return Photos(name, ROOT / "splits/photos_v1.csv", ROOT / f"splits/photo_status_{STUDENTS[name]}.csv",
                      PRIVATE / "detections.csv", WORK / "crops/v1", read)
    if name == "practice":
        def read(photo):
            return cv2.cvtColor(cv2.imread(str(PRACTICE / "images" / f"{photo}.jpg"), cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)

        return Photos(name, PRACTICE / "photos.csv", PRACTICE / "status.csv", PRACTICE / "detections.csv",
                      PRACTICE / "crops", read)
    raise ValueError("the photos must be 'students', 'students_v2' or 'practice'")
