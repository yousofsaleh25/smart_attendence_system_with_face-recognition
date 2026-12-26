"""Open every photo and every video frame, and save proof that the inputs are intact.

Run in the main environment, from anywhere:
    python scripts/audit_inputs.py

Writes:
    private/photo_index.csv     one row per photo, with its path and SHA-256 (holds names, never commit)
    results/audit_inputs.json   counts and video properties only

Exit code 1 means that a file could not be read or a count differs from what CLAUDE.md records.
Nothing here detects or recognises faces.
"""

import csv
import hashlib
import io
import json
import re
import sys
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
OLD = ROOT / "Smart_Attendence_System"
EXPECTED = {
    "students": 25,
    "photos": 113,
    "students_by_photo_count": {"3": 2, "4": 8, "5": 15},
    "photos_with_exif": 0,
    "photos_by_filename_date": {"2022-03-23": 91, "2022-04-01": 22},
    "students_by_filename_date": {"2022-03-23": 20, "2022-04-01": 5},
    "students_with_both_dates": 0,
}
EXPECTED_VIDEO = {"test.mp4": (352, 640, 30.0, 24.1), "test2.mp4": (352, 640, 30.0, 24.9)}


def read_photo(path):
    """Decode all pixels with two independent libraries, so a truncated file cannot pass."""
    row = {"path": path.relative_to(OLD).as_posix(), "error": ""}
    try:
        data = path.read_bytes()
        row |= {"bytes": len(data), "sha256": hashlib.sha256(data).hexdigest()}
        with Image.open(io.BytesIO(data)) as image:
            image.load()
            row |= {"width": image.width, "height": image.height, "mode": image.mode, "format": image.format}
            row["exif_tags"] = len(image.getexif())
        pixels = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
        if pixels is None or pixels.shape[:2] != (row["height"], row["width"]):
            row["error"] = "decoders disagree"
        elif not data.rstrip(b"\0").endswith(b"\xff\xd9"):
            row["error"] = "no JPEG end marker"
    except Exception as error:  # Only the type: the message would contain the path, and so a name.
        row["error"] = type(error).__name__
    match = re.search(r"\d{4}-\d{2}-\d{2}", path.name)
    row["filename_date"] = match.group() if match else ""
    return row


def read_video(path):
    capture = cv2.VideoCapture(str(path))
    declared = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
    fps = capture.get(cv2.CAP_PROP_FPS)
    sizes, frames = Counter(), 0
    while True:
        ok, frame = capture.read()
        if not ok:
            break
        frames += 1
        sizes[f"{frame.shape[1]}x{frame.shape[0]}"] += 1
    capture.release()
    return {
        "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        "frames_declared": declared,
        "frames_decoded": frames,
        "frame_sizes": dict(sizes),
        "fps": round(fps, 3),
        "seconds": round(frames / fps, 2) if fps else None,
    }


def main():
    folders = sorted(p for p in (OLD / "images").iterdir() if p.is_dir())
    files = [p for folder in folders for p in sorted(folder.iterdir())]
    with ThreadPoolExecutor(8) as pool:
        rows = list(pool.map(read_photo, files))

    (ROOT / "private").mkdir(exist_ok=True)
    columns = ["path", "sha256", "bytes", "width", "height", "mode", "format", "exif_tags", "filename_date", "error"]
    with open(ROOT / "private/photo_index.csv", "w", newline="", encoding="utf-8-sig") as out:
        writer = csv.DictWriter(out, columns, restval="")
        writer.writeheader()
        writer.writerows(rows)

    per_student = Counter(str(sum(1 for r in rows if r["path"].split("/")[1] == f.name)) for f in folders)
    dates = {f.name: {r["filename_date"] for r in rows if r["path"].split("/")[1] == f.name} for f in folders}
    found = {
        "students": len(folders),
        "photos": len(rows),
        "students_by_photo_count": dict(sorted(per_student.items())),
        "photos_with_exif": sum(bool(r.get("exif_tags")) for r in rows),
        "photos_by_filename_date": dict(sorted(Counter(r["filename_date"] for r in rows).items())),
        "students_by_filename_date": dict(sorted(Counter(d for s in dates.values() for d in s).items())),
        "students_with_both_dates": sum(len(s) > 1 for s in dates.values()),
    }
    hashes = Counter(r.get("sha256") for r in rows)
    sizes = Counter((r.get("width"), r.get("height")) for r in rows)
    videos = {name: read_video(OLD / "test_video" / name) for name in EXPECTED_VIDEO}

    checks = {f"photos: {key}": found[key] == value for key, value in EXPECTED.items()}
    checks["photos: all decode fully"] = not any(r["error"] for r in rows)
    checks["photos: no identical files"] = max(hashes.values()) == 1
    for name, (width, height, fps, seconds) in EXPECTED_VIDEO.items():
        v = videos[name]
        checks[f"{name}: every declared frame decodes"] = v["frames_decoded"] == v["frames_declared"] > 0
        checks[f"{name}: size, rate and length"] = (
            list(v["frame_sizes"]) == [f"{width}x{height}"] and v["fps"] == fps and abs(v["seconds"] - seconds) < 0.1
        )
    result = {
        "checks": checks,
        "photos": found
        | {
            "errors": dict(Counter(r["error"] for r in rows if r["error"])),
            "distinct_image_sizes": len(sizes),
            "formats": dict(Counter(r.get("format") for r in rows)),
            "modes": dict(Counter(r.get("mode") for r in rows)),
            "shorter_side_px": {"min": min(min(s) for s in sizes), "max": max(min(s) for s in sizes)},
        },
        "videos": videos,
    }
    with open(ROOT / "results/audit_inputs.json", "w", encoding="utf-8", newline="\n") as out:
        json.dump(result, out, indent=2)
        out.write("\n")
    for name, passed in checks.items():
        print("PASS" if passed else "FAIL", name)
    return 0 if all(checks.values()) else 1


if __name__ == "__main__":
    try:
        sys.exit(main())
    except Exception as error:  # A traceback could print a folder name.
        print(f"audit_inputs: could not run: {type(error).__name__}", file=sys.stderr)
        sys.exit(2)
