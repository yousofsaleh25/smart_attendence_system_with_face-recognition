"""Make small imitations of Pgu-Face and ChokePoint from public FEI photos, to test the complete pipeline before the plan runs.

    python scripts/practice_public.py build            then detect_public.py and run_public.py with 'practice'

FEI photos may not be shared, so everything stays in ATTENDANCE_WORK/practice. People and photos are chosen by number:
    Pgu-Face      people 1 to 50; photo 11 enrols, 12 and 6 are the second session, 5 and 6 get a black bar over the eyes
    ChokePoint    people 1 to 25 enrolled with photos 11 and 12, people 26 to 29 unknown; walks use photos 5, 6 and 13,
                  pasted at growing sizes onto an empty grey picture, with labels from the faces found in the original photos
"""

import sys
import zipfile
from pathlib import Path

import cv2
import numpy as np
import yaml

sys.path[:0] = [str(Path(__file__).resolve().parents[1] / "src"), str(Path(__file__).resolve().parent)]
from attendance.dataset import PRACTICE
from attendance.faces import build_detector, detect
from attendance.photos import ROOT, run_safely, write_csv, write_rgb
from publicsets.data import ROOTS

EYES = [15, 22, 30, 45, 60]  # Eye distance in pixels, one frame each
WALK_PHOTOS = {"1": 5, "2": 6, "3": 13}  # One photo per camera


def read(archive, person, number):
    data = archive.read(f"{person}-{number:02d}.jpg")
    return cv2.cvtColor(cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)


def bar(image, eyes):
    """A black bar over both eyes, as a rough imitation of sunglasses."""
    image, gap = image.copy(), np.linalg.norm(eyes[1] - eyes[0])
    (x0, y0), (x1, y1) = eyes.min(0) - [0.45 * gap, 0.25 * gap], eyes.max(0) + [0.45 * gap, 0.25 * gap]
    image[max(0, int(y0)) : int(y1), max(0, int(x0)) : int(x1)] = 0
    return image


def frame(image, eyes, distance, left, top):
    """The photo on an 800x600 grey picture, scaled to an eye distance, and where the eyes are then."""
    ratio = distance / np.linalg.norm(eyes[1] - eyes[0])
    small = cv2.resize(image, None, fx=ratio, fy=ratio, interpolation=cv2.INTER_AREA)
    canvas = np.full((600, 800, 3), 128, np.uint8)
    part = small[: 600 - top, : 800 - left]
    canvas[top : top + part.shape[0], left : left + part.shape[1]] = part
    return canvas, eyes * ratio + [left, top]


def main():
    archive = zipfile.ZipFile(PRACTICE / "download/originalimages_part1.zip")
    detector = build_detector(yaml.safe_load((ROOT / "configs/detection.yaml").read_text("utf-8"))["detector"])
    pguface, chokepoint, rows, labels = ROOTS["practice_pguface"], ROOTS["practice_chokepoint"], [], {}
    for person in range(1, 51):
        photos = {n: read(archive, person, n) for n in (11, 12, 5, 6, 13)}
        eyes = {n: detect(detector, photos[n])[0]["landmarks"][:2] for n in ((5, 6, 13) if person <= 29 else (5, 6))}
        for number, (condition, image) in enumerate([("session1_bare", photos[11]), ("session1_sunglasses", bar(photos[5], eyes[5])),
                                                     ("session2_bare", photos[12]), ("session2_sunglasses", bar(photos[6], eyes[6]))], 1):
            name = f"{person:03d}/img{number:02d}.jpg"
            write_rgb(pguface / "extracted" / name, image)
            rows.append({"photo_id": f"{person:03d}_{number}", "person": f"{person:03d}", "condition": condition, "path": name})
        if person > 29:
            continue
        for kind, n in (("Neutral", 11), ("Smile", 12)):
            write_rgb(chokepoint / "extracted/Still" / kind / f"ID{person:04d}.JPG", photos[n])
        for portal in "12" if person <= 25 else "2":
            take = "2" if person in (25, 26) else "1"
            for direction in "EL":
                for sequence in "12":
                    for camera, n in WALK_PHOTOS.items():
                        video = f"P{portal}{direction}_S{sequence}_C{camera}" + (f".{take}" if portal == "2" else "")
                        for i, distance in enumerate(EYES):
                            shift = 20 * int(sequence) + 10 * int(portal) + 15 * (direction == "L")
                            image, where = frame(photos[n], eyes[n], distance * (0.8 if portal == "2" else 1), 40 + shift, 30 + shift)
                            number = f"{person * 100 + i:08d}"
                            write_rgb(chokepoint / "extracted" / video.split("_C")[0] / video / f"{number}.jpg", image)
                            points = "".join(f'<{t} x="{x:.0f}" y="{y:.0f}"/>' for t, (x, y) in zip(("leftEye", "rightEye"), where))
                            labels.setdefault(video, []).append(f'<frame number="{number}"><person id="{person:04d}">{points}</person></frame>')
    write_csv(pguface / "index.csv", rows, list(rows[0]))
    (pguface / "longer_gap.txt").write_bytes("".join(f"{person:03d}\n" for person in range(1, 51, 5)).encode())  # Invented: every fifth person
    folder = chokepoint / "extracted/groundtruth/groundtruth"
    folder.mkdir(parents=True, exist_ok=True)
    for video, lines in labels.items():
        (folder / f"{video}.xml").write_text(f'<dataset name="{video}">{"".join(lines)}</dataset>', "utf-8")
    print(f"{len(rows)} photos and {sum(map(len, labels.values()))} frames in {len(labels)} videos")
    return 0


if __name__ == "__main__":
    sys.exit(run_safely(main))
