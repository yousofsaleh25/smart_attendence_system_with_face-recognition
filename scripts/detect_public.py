"""Run the face detector once on the public images, with the settings of the student photos. No recognition model runs.

    python scripts/detect_public.py chokepoint portal1     also portal2 and stills
    python scripts/detect_public.py pguface photos
    python scripts/detect_public.py chokepoint summary     missed faces in each condition, results/public/faces_*.json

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
from bisect import bisect_right
from pathlib import Path

import yaml

sys.path[:0] = [str(Path(__file__).resolve().parents[1] / "src"), str(Path(__file__).resolve().parent)]
from attendance.experiment import write_whole
from attendance.photos import ROOT, read_csv, run_safely
from publicsets.chokepoint import is_labelled_person, people
from publicsets.data import COLUMNS, CONFIG, ROOTS, items, labels, read_image
from run_experiment import git

BLOCK, WORKERS = 250, 4  # Eight processes were hardly faster and filled the memory.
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
    if key in CONFIG["chokepoint"]["unreadable"]:
        return {"key": key, "faces_found": 0, "usable": "no", "another_box_fits": "no"}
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


def tally(rows):
    """How often no face was found, and how often the largest box was not the labelled person's."""
    n, none, wrong = len(rows), sum(r["faces_found"] == "0" for r in rows), [r for r in rows if r["faces_found"] != "0" and r["usable"] == "no"]
    return {"images": n, "no_face": none, "largest_box_is_not_the_labelled_person": len(wrong), "of_these_another_box_fits": sum(r["another_box_fits"] == "yes" for r in wrong),
            "missed": none + len(wrong), "missed_share": round((none + len(wrong)) / n, 4) if n else None}


def summary(root, dataset):
    """Missed faces in each condition. This is about the detector only, which is the same for all models."""
    def read(part):
        return {r["key"]: r for r in read_csv(root / "detections" / f"{part}.csv")}

    if "pguface" in dataset:
        rows, conditions = read("photos"), read_csv(root / "index.csv")
        return {c: tally([rows[r["photo_id"]] for r in conditions if r["condition"] == c]) for c in sorted({r["condition"] for r in conditions})}
    passages, edges, report = labels(root), CONFIG["chokepoint"]["eye_distance_edges"], {"stills": tally(list(read("stills").values()))}
    enrolled = set(people(passages)[0])
    names = [f"below {edges[0]}", *(f"{a} to {b}" for a, b in zip(edges, edges[1:])), f"{edges[-1]} and more"]
    for portal in "12":
        rows, chosen = read(f"portal{portal}"), [p for p in passages if p.portal == portal]
        groups = {name: [] for name in names}
        for frame in (f for p in chosen for f in p.frames if f.eye_distance is not None):
            groups[names[bisect_right(edges, frame.eye_distance)]].append(rows[frame.key])
        usable = {p.key: sum(rows[f.key]["usable"] == "yes" for f in p.frames) for p in chosen}
        report[f"portal{portal}"] = {
            "all_frames": tally(list(rows.values())),
            "by_camera": {c: tally([rows[f.key] for p in chosen if p.camera == c for f in p.frames]) for c in "123"},
            "by_direction": {n: tally([rows[f.key] for p in chosen if p.direction == d for f in p.frames]) for n, d in (("entering", "E"), ("leaving", "L"))},
            "by_labelled_eye_distance_in_pixels": {n: tally(r) for n, r in groups.items()},
            "images_that_cannot_be_read": [k for k in CONFIG["chokepoint"]["unreadable"] if k in rows],
            "passages": len(chosen), "passages_without_a_usable_face": sorted(k for k, n in usable.items() if n == 0),
            "of_these_enrolled_people": sum(p.person in enrolled and usable[p.key] == 0 for p in chosen),
            "usable_frames_per_passage_min_median_max": [min(usable.values()), sorted(usable.values())[len(usable) // 2], max(usable.values())]}
    return report


def main():
    dataset, part = sys.argv[1:3]
    if part == "summary":
        report = summary(ROOTS[dataset], dataset)
        if not dataset.startswith("practice"):
            write_whole(ROOT / f"results/public/faces_{dataset}.json", (json.dumps(report, indent=2) + "\n").encode())
        print(json.dumps(report, indent=1))
        return 0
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
