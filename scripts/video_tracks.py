"""Group the faces in a clip into tracks and build the local pages on which a person labels them.

    python scripts/video_tracks.py detect test2     private/video/tracks_test2.json
    python scripts/video_tracks.py pages            pages and pictures in ATTENDANCE_WORK/labelling/v1

Uses the face detector only. No recognition model is loaded, and nothing on the pages suggests who a person is. Every
detected face belongs to exactly one track. The pages show IDs and no names, and they work without internet.
"""

import hashlib
import json
import shutil
import sys
from pathlib import Path

import cv2
import numpy as np
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from attendance.faces import build_detector, detect, square_crop
from attendance.photos import PHOTOS, PRIVATE, ROOT, WORK, run_safely, write_rgb

OUT = WORK / "labelling/v1"


def frames(path):
    clip = cv2.VideoCapture(str(path))
    if not clip.isOpened():
        raise ValueError("the clip cannot be opened")
    while True:
        ok, image = clip.read()
        if not ok:
            return
        yield cv2.cvtColor(image, cv2.COLOR_BGR2RGB)


def overlap(a, b):
    """Intersection over union of two boxes."""
    width, height = min(a[2], b[2]) - max(a[0], b[0]), min(a[3], b[3]) - max(a[1], b[1])
    if width <= 0 or height <= 0:
        return 0.0
    area = lambda box: (box[2] - box[0]) * (box[3] - box[1])
    return width * height / (area(a) + area(b) - width * height)


def link(faces_per_frame, min_overlap, max_gap_frames):
    """Return tracks, each a list of (frame, position of the face in that frame).

    In every frame the most overlapping pairs of track and face are joined first, one face per track.
    """
    tracks = []
    for number, faces in enumerate(faces_per_frame):
        open_tracks = [t for t, track in enumerate(tracks) if number - track[-1][0] <= max_gap_frames + 1]
        pairs = sorted(((overlap(faces_per_frame[tracks[t][-1][0]][tracks[t][-1][1]]["box"], face["box"]), -t, -f)
                        for t in open_tracks for f, face in enumerate(faces)), reverse=True)
        used_tracks, used_faces = set(), set()
        for value, t, f in pairs:
            if value >= min_overlap and -t not in used_tracks and -f not in used_faces:
                tracks[-t].append((number, -f))
                used_tracks.add(-t)
                used_faces.add(-f)
        tracks += [[(number, f)] for f in range(len(faces)) if f not in used_faces]
    return tracks


def find_tracks(path, find, settings):
    """Run `find` on every frame and link the faces."""
    found = [find(image) for image in frames(path)]
    clip = cv2.VideoCapture(str(path))
    tracks = [{"id": f"T{n:03d}", "faces": [{"frame": i, "box": np.asarray(found[i][f]["box"]).tolist(), "score": found[i][f]["score"],
                                             "landmarks": np.asarray(found[i][f]["landmarks"]).tolist()} for i, f in track]}
              for n, track in enumerate(link(found, **settings), 1)]
    if sum(len(t["faces"]) for t in tracks) != sum(map(len, found)):
        raise ValueError("a face is missing from the tracks")
    return {"clip_sha256": hashlib.sha256(path.read_bytes()).hexdigest(), "frames": len(found), "frames_per_second": clip.get(cv2.CAP_PROP_FPS), "tracks": tracks}


def spread(faces, count):
    """At most `count` faces, evenly spread from the first to the last."""
    return [faces[i] for i in sorted({round(x) for x in np.linspace(0, len(faces) - 1, min(count, len(faces)))})]


def contact_sheet(images, columns=6, size=150):
    """Put equal squares into rows, on a grey background."""
    rows = -(-len(images) // columns)
    sheet = np.full((rows * size, min(columns, len(images)) * size, 3), 230, np.uint8)
    for n, image in enumerate(images):
        y, x = n // columns * size, n % columns * size
        sheet[y : y + size, x : x + size] = cv2.resize(image, (size, size), interpolation=cv2.INTER_LINEAR)
    return sheet


def make_pictures(path, tracks, folder, settings):
    """One contact sheet per track, and the whole frame at the middle of the track with a box around the face."""
    chosen = {t["id"]: spread(t["faces"], settings["faces"]) for t in tracks}
    middle = {t["id"]: t["faces"][len(t["faces"]) // 2] for t in tracks}
    crops = {name: [] for name in chosen}
    for number, image in enumerate(frames(path)):
        for name, faces in chosen.items():
            crops[name] += [square_crop(image, np.array(f["box"]), settings["box_scale"], 150) for f in faces if f["frame"] == number]
            if middle[name]["frame"] == number:
                x0, y0, x1, y1 = (round(v) for v in middle[name]["box"])
                write_rgb(folder / f"{name}_frame.jpg", cv2.rectangle(image.copy(), (x0 - 3, y0 - 3), (x1 + 3, y1 + 3), (0, 200, 60), 2))
    for name, images in crops.items():
        write_rgb(folder / f"{name}.jpg", contact_sheet(images))


def write_page(out, clip, found, students):
    """The page of one clip. `out` can be copied to another computer as a whole, because its links are relative."""
    fps = found["frames_per_second"]
    data = {"clip": clip, "asks_entered": clip == "test2", "students": students, "seconds": round(found["frames"] / fps, 1),
            "tracks": [{"id": t["id"], "faces": len(t["faces"]), "from": round(t["faces"][0]["frame"] / fps, 1), "to": round(t["faces"][-1]["frame"] / fps, 1)}
                       for t in found["tracks"]]}
    data["page_id"] = hashlib.sha256(json.dumps([data, found], sort_keys=True).encode()).hexdigest()[:12]
    template = (ROOT / "scripts/label_page.html").read_text("utf-8")
    out.mkdir(parents=True, exist_ok=True)
    (out / f"label_{clip}.html").write_text(template.replace("/*DATA*/null", json.dumps(data)), "utf-8")
    return data


def write_reference(out, pictures):
    """The students' photos by ID. pictures: {student: {photo ID: RGB image}}"""
    parts = []
    for student, photos in sorted(pictures.items()):
        for photo, image in photos.items():
            write_rgb(out / "reference" / f"{photo}.jpg", image)
        parts.append(f"<section><h2>{student}</h2>" + "".join(f'<img src="reference/{p}.jpg" alt="{p}">' for p in photos) + "</section>")
    (out / "reference.html").write_text(
        '<!DOCTYPE html><html lang="en"><head><meta charset="utf-8"><meta http-equiv="Content-Security-Policy" content="default-src \'none\'; '
        "img-src file:; style-src 'unsafe-inline'\"><title>Students by ID</title><style>body{font:16px/1.5 'Segoe UI',sans-serif;margin:20px;"
        "background:#f4f6f8;color:#1c2430}main{display:grid;grid-template-columns:repeat(auto-fill,minmax(360px,1fr));gap:12px}section{background:#fff;"
        "border:1px solid #d5dbe3;border-radius:8px;padding:12px}h2{margin:0 0 8px}img{width:110px;height:110px;margin:0 6px 6px 0}</style></head>"
        "<body><h1>Students by ID</h1><p>Use your browser's search (Ctrl+F) to jump to an ID. This page shows no names.</p><main>"
        + "".join(parts) + "</main></body></html>", "utf-8")


def main():
    settings = yaml.safe_load((ROOT / "configs/video.yaml").read_text("utf-8"))
    if sys.argv[1] == "detect":
        import torch

        clip = sys.argv[2]
        if clip not in settings["clips"]:
            raise ValueError("unknown clip")
        torch.set_num_threads(4)  # So that both clips can run at the same time.
        detector = build_detector(yaml.safe_load((ROOT / "configs/detection.yaml").read_text("utf-8"))["detector"])
        found = find_tracks(PHOTOS / "test_video" / f"{clip}.mp4", lambda image: detect(detector, image), settings["tracks"])
        target = PRIVATE / "video" / f"tracks_{clip}.json"
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(json.dumps(found), "utf-8")
        sizes = [len(t["faces"]) for t in found["tracks"]]
        print(f"{clip}: {found['frames']} frames, {sum(sizes)} faces, {len(sizes)} tracks, {sum(n < 3 for n in sizes)} of them with fewer than 3 faces")
        return 0
    from attendance.dataset import open_photos

    photos = open_photos("students_v2")
    crops = {}
    for row in photos.rows:
        name = row["photo_id"]
        if name in photos.detected:
            crops.setdefault(row["student_id"], {})[name] = square_crop(photos.original(name), photos.faces[name]["box"], settings["sheet"]["box_scale"], 220)
    write_reference(OUT, crops)
    for clip in settings["clips"]:
        source, found = PHOTOS / "test_video" / f"{clip}.mp4", json.loads((PRIVATE / "video" / f"tracks_{clip}.json").read_text("utf-8"))
        if hashlib.sha256(source.read_bytes()).hexdigest() != found["clip_sha256"]:
            raise ValueError(f"{clip} has changed since detection")
        make_pictures(source, found["tracks"], OUT / clip, settings["sheet"])
        shutil.copyfile(source, OUT / f"{clip}.mp4")
        data = write_page(OUT, clip, found, photos.people)
        print(f"{clip}: page {data['page_id']}, {len(data['tracks'])} tracks")
    print(f"{len(crops)} students on the reference sheet")
    return 0


if __name__ == "__main__":
    sys.exit(run_safely(main))
