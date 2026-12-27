"""Run the face detector once on the public images, with the settings of the student photos. No recognition model runs.

    python scripts/detect_public.py chokepoint portal1     also portal2 and stills
    python scripts/detect_public.py pguface photos

Needs a clean commit, so that the settings are fixed before the detector sees an image. Finished blocks are kept, so an
interrupted run continues. The largest box is chosen, as before. In the video the labels then decide whether that box
holds the labelled person; if not, the frame counts as missed. The labels never change a box.
"""

import csv
import hashlib
import io
import json
import multiprocessing
import sys
import time
from pathlib import Path

import yaml

sys.path[:0] = [str(Path(__file__).resolve().parents[1] / "src"), str(Path(__file__).resolve().parent)]
from attendance.experiment import write_whole
from attendance.photos import ROOT, read_csv, run_safely
from publicsets.chokepoint import is_labelled_person
from publicsets.data import COLUMNS, ROOTS, items, read_image
from run_experiment import git

BLOCK, WORKERS = 250, 8
SETTINGS = yaml.safe_load((ROOT / "configs/detection.yaml").read_text("utf-8"))["detector"]
detector = None


def start():
    global detector
    import torch

    from attendance.faces import build_detector

    torch.set_num_threads(1)  # One thread for each of the parallel processes.
    detector = build_detector(SETTINGS)


def one(item):
    from attendance.faces import detect

    key, path, eyes = item
    image = read_image(path)
    faces = detect(detector, image)
    row = {"key": key, "faces_found": len(faces), "width": image.shape[1], "height": image.shape[0], "usable": "no", "another_box_fits": "no"}
    if faces:
        box = faces[0]["box"]
        row |= dict(zip(("x1", "y1", "x2", "y2"), (round(float(v), 3) for v in box)))
        row |= {"score": round(faces[0]["score"], 5), "landmarks": json.dumps(faces[0]["landmarks"].round(3).tolist())}
        fits = eyes is None or is_labelled_person(box, eyes)
        row["usable"] = "yes" if fits else "no"
        row["another_box_fits"] = "yes" if not fits and any(is_labelled_person(f["box"], eyes) for f in faces[1:]) else "no"
    return row


def block(job):
    path, part = job
    text = io.StringIO()
    writer = csv.DictWriter(text, COLUMNS, lineterminator="\n")
    writer.writeheader()
    writer.writerows(one(item) for item in part)
    write_whole(path, text.getvalue().encode())


def run(root, part, workers=WORKERS, size=BLOCK):
    everything = items(root, part)
    folder, target = root / "detections" / f"{part}_blocks", root / "detections" / f"{part}.csv"
    blocks = [(folder / f"{i // size:05d}.csv", everything[i : i + size]) for i in range(0, len(everything), size)]
    todo = [b for b in blocks if not b[0].exists()]
    if todo and not target.exists():
        with multiprocessing.get_context("spawn").Pool(min(workers, len(todo)), start) as pool:
            for n, _ in enumerate(pool.imap_unordered(block, todo), 1):
                if n % 20 == 0:
                    print(f"{time.strftime('%H:%M:%S')} {n} of {len(todo)} blocks", flush=True)
    if not target.exists():
        parts = [path.read_text("utf-8").splitlines(keepends=True) for path, _ in blocks]
        write_whole(target, "".join([parts[0][0], *(line for p in parts for line in p[1:])]).encode())
    rows = read_csv(target)
    if [r["key"] for r in rows] != [k for k, _, _ in everything]:
        raise ValueError(f"{part}: images are missing from the detections")
    return rows


def main():
    dataset, part = sys.argv[1:3]
    if not dataset.startswith("practice") and git("status", "--porcelain"):
        raise ValueError("there are uncommitted changes, so the settings are not fixed yet")
    root, started = ROOTS[dataset], time.time()
    digest = hashlib.sha256(json.dumps(SETTINGS, sort_keys=True).encode()).hexdigest()
    record = root / "detections" / f"{part}.json"
    if record.exists() and json.loads(record.read_text("utf-8"))["settings_sha256"] != digest:
        raise ValueError("these images were detected with other settings")
    if not record.exists():
        write_whole(record, json.dumps({"settings_sha256": digest, "commit": git("rev-parse", "HEAD")}).encode())
    rows = run(root, part)
    print(f"{part}: {len(rows)} images, {sum(r['faces_found'] == '0' for r in rows)} without a face, "
          f"{sum(r['usable'] == 'yes' for r in rows)} usable, {(time.time() - started) / 60:.1f} minutes")
    return 0


if __name__ == "__main__":
    sys.exit(run_safely(main))
