"""Find the private photos by ID, so that other scripts need not handle the folder names, which are real names."""

import csv
import hashlib
import os
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
PRIVATE = ROOT / "private"
PHOTOS = ROOT / "Smart_Attendence_System"
WORK = Path(os.environ.get("ATTENDANCE_WORK", "D:/attendance_work"))
PHOTO_MAP = PRIVATE / "photo_map.csv"


def read_csv(path):
    with open(path, newline="", encoding="utf-8-sig") as stream:
        return list(csv.DictReader(stream))


def write_csv(path, rows, columns):
    path.parent.mkdir(parents=True, exist_ok=True)
    # The BOM lets Excel show Arabic text correctly. Files for publication do not use this function.
    with open(path, "w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.DictWriter(stream, columns)
        writer.writeheader()
        writer.writerows(rows)


def load_photo_map():
    """Rows with photo_id, student_id, path and sha256, in ID order."""
    return sorted(read_csv(PHOTO_MAP), key=lambda row: row["photo_id"])


def read_rgb(row):
    """Read one photo as an RGB array, after checking that it is the file that was audited."""
    data = (PHOTOS / row["path"]).read_bytes()
    if hashlib.sha256(data).hexdigest() != row["sha256"]:
        raise ValueError(f"{row['photo_id']} has changed since the audit")
    image = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
    return cv2.cvtColor(image, cv2.COLOR_BGR2RGB)


def write_rgb(path, image):
    """Save an RGB array. cv2.imwrite cannot handle every Windows path, so encode first."""
    ok, data = cv2.imencode(path.suffix, cv2.cvtColor(image, cv2.COLOR_RGB2BGR))
    if not ok:
        raise ValueError("could not encode an image")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data.tobytes())


def run_safely(main):
    """Run a script without letting a traceback print a path, because paths contain names."""
    try:
        return main()
    except SystemExit:
        raise
    except Exception as error:
        place = error.__traceback__
        while place.tb_next:
            place = place.tb_next
        name = Path(place.tb_frame.f_code.co_filename).name
        detail = str(error) if type(error) is ValueError and "Smart" not in str(error) else ""
        print(f"FAILED {type(error).__name__} in {name} line {place.tb_lineno} {detail}")
        return 2
