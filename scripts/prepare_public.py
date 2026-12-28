"""Check and unpack the two public datasets, and count what is in them. No recognition model is used here.

    python scripts/prepare_public.py check      compare every downloaded file with the publisher's checksum
    python scripts/prepare_public.py extract    unpack every complete archive that is not unpacked yet
    python scripts/prepare_public.py count      count people, photos, sessions and walks; results/public_data.json

Everything stays in ATTENDANCE_WORK/public, outside the repository. An archive is unpacked only if its checksum is right.
"""

import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import tarfile
import zipfile
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from attendance.photos import ROOT, WORK, run_safely, write_csv
from publicsets.chokepoint import people, read_labels
from publicsets.data import CONFIG

PUBLIC = WORK / "public"
CHOKEPOINT, PGUFACE = PUBLIC / "chokepoint", PUBLIC / "pguface"
CONDITIONS = {1: "session1_bare", 2: "session1_sunglasses", 3: "session2_bare", 4: "session2_sunglasses"}


def published():
    """{dataset: [(file, size, algorithm, checksum)]} from the records of the two repositories."""
    zenodo = json.loads((CHOKEPOINT / "zenodo_record.json").read_text("utf-8"))["files"]
    mendeley = json.loads((PGUFACE / "files.json").read_text("utf-8"))
    return {"chokepoint": [(f["key"], f["size"], *f["checksum"].split(":")) for f in zenodo],
            "pguface": [(f["filename"], f["size"], "sha256", f["content_details"]["sha256_hash"]) for f in mendeley]}


def state(dataset, name, size, algorithm, checksum):
    path = PUBLIC / dataset / "download" / name
    if not path.exists():
        return "missing"
    if path.stat().st_size != size:
        return "incomplete"
    with open(path, "rb") as stream:
        return "ok" if hashlib.file_digest(stream, algorithm).hexdigest() == checksum else "WRONG CHECKSUM"


def check():
    jobs = [(d, *f) for d, files in published().items() for f in files]
    with ThreadPoolExecutor(4) as pool:
        states = list(pool.map(lambda j: state(*j), jobs))
    return {d: {j[1]: s for j, s in zip(jobs, states) if j[0] == d} for d in published()}


def unpack(archive, target):
    """Unpack a tar, zip or rar file. Paths that leave the folder are refused."""
    if archive.name.endswith(".rar"):
        # Windows' own tar reads rar files. It refuses absolute paths and '..' by default.
        subprocess.run([Path(os.environ["SystemRoot"]) / "System32/tar.exe", "-xf", archive, "-C", target], check=True, capture_output=True)
    elif archive.suffix == ".zip":
        with zipfile.ZipFile(archive) as stream:
            stream.extractall(target)  # Drops drive letters, leading slashes and '..'.
    else:
        with tarfile.open(archive, "r|xz") as stream:  # Read once from start to end.
            stream.extractall(target, filter="data")


def unpack_all(archive, target):
    unpack(archive, target)
    for inner in sorted(target.rglob("*.tar.xz")):  # The video archives hold one more archive per camera.
        unpack(inner, target)
        inner.unlink()


def extract(states):
    """Each archive goes into its own new folder, which gets its final name only when it is complete."""
    def one(job):
        dataset, name = job
        target = PUBLIC / dataset / "extracted" / re.sub(r"\.(tar\.xz|zip|rar)$", "", name)
        if target.exists():
            return None
        temporary = target.with_name(target.name + ".part")
        shutil.rmtree(temporary, ignore_errors=True)
        temporary.mkdir(parents=True)
        unpack_all(PUBLIC / dataset / "download" / name, temporary)
        temporary.rename(target)
        return target.name

    jobs = [(d, n) for d, files in states.items() for n, s in files.items() if s == "ok" and re.search(r"\.(tar\.xz|zip|rar)$", n)]
    with ThreadPoolExecutor(5) as pool:
        return [n for n in pool.map(one, jobs) if n]


def video_folders():
    """{video: folder of its images}, for example P2E_S1_C1.1"""
    return {f.name: f for f in (CHOKEPOINT / "extracted").glob("P[12][EL]_S[1-4]/P*") if f.is_dir()}


def count_chokepoint():
    from PIL import Image

    passages = read_labels(CHOKEPOINT / "extracted/groundtruth/groundtruth")
    enrolled, unknown = people(passages)
    folders, frames = video_folders(), [f for p in passages for f in p.frames]
    files = {v: {f.stem for f in folder.glob("*.jpg")} for v, folder in folders.items()}
    videos = {f.video for f in frames}
    distances = sorted(f.eye_distance for f in frames if f.eye_distance)
    walks = {p.walk: p for p in passages}
    stills = {}
    for file in sorted((CHOKEPOINT / "extracted/Still").rglob("*.JPG")):
        with Image.open(file) as image:
            date = image.getexif().get_ifd(0x8769).get(0x9003, "")[:10].replace(":", "-")
            stills.setdefault(file.stem.removeprefix("ID"), []).append((file.parent.name, date, image.size))
    cameras = defaultdict(set)
    for p in passages:
        cameras[p.walk].add(p.camera)
    return {
        "label_files": len(list((CHOKEPOINT / "extracted/groundtruth/groundtruth").glob("*.xml"))),
        "people_at_portal_1": len(enrolled), "people_at_portal_2": len(enrolled) + len(unknown), "only_at_portal_2": unknown,
        "walks": len(walks), "walks_per_portal": dict(Counter(p.portal for p in walks.values())),
        "passages": len(passages), "passages_per_portal": dict(Counter(p.portal for p in passages)),
        "walks_without_a_label_from_one_camera": {w: sorted(set("123") - c) for w, c in sorted(cameras.items()) if len(c) < 3},
        "people_per_day_at_portal_2": {"2010-05-14 (take 1)": len({p.person for p in passages if p.portal == "2" and p.take == "1"}),
                                       "2010-05-31 (take 2)": sorted({p.person for p in passages if p.portal == "2" and p.take == "2"})},
        "labelled_frames": len(frames), "labelled_frames_per_portal": dict(Counter(f.video[1] for f in frames)),
        "labelled_frames_per_passage_min_median_max": [min(n := sorted(len(p.frames) for p in passages)), n[len(n) // 2], n[-1]],
        "frames_with_one_eye_labelled": sorted(f.key for f in frames if len(f.eyes) < 2),
        "frames_with_the_eyes_in_reverse_order": sorted(f.key for f in frames if len(f.eyes) == 2 and f.eyes[0][0] > f.eyes[1][0]),
        "passages_with_a_gap_of_more_than_30_frames": sorted(
            p.key for p in passages if any(int(b.number) - int(a.number) > 30 for a, b in zip(p.frames, p.frames[1:]))),
        "eye_distance_pixels_at_0_5_25_50_75_95_100_percent": [round(distances[round(q * (len(distances) - 1))], 1) for q in (0, .05, .25, .5, .75, .95, 1)],
        "videos_with_labels": len(videos), "videos_unpacked": len(videos & folders.keys()),
        "labelled_frames_without_an_image": sum(f.number not in files.get(f.video, set()) for f in frames if f.video in folders),
        "still_photos": sum(map(len, stills.values())), "people_with_a_neutral_and_a_smiling_still": sum(len(v) == 2 for v in stills.values()),
        "still_dates": {d: sorted(p for p, v in stills.items() if {x[1] for x in v} == {d}) if d != "2010-04-16" else
                        sum({x[1] for x in v} == {d} for v in stills.values()) for d in sorted({x[1] for v in stills.values() for x in v})},
        "every_enrolled_person_has_stills_from_portal_1_day": all({x[1] for x in stills.get(p, [("", "")])} == {"2010-04-16"} for p in enrolled),
    }


def without_copies(rows, hashes):
    """Remove the people named in the settings, but only if all their photos are byte-for-byte those of the other person."""
    same = {key: frozenset(keys) for keys in hashes.values() for key in keys}
    copies = {copy: kept for copy, kept in CONFIG["pguface"]["copies"].items() if any(r["person"] == copy for r in rows)}
    for copy, kept in copies.items():
        if not all(f"{kept}_{n}" in same.get(f"{copy}_{n}", ()) for n in CONDITIONS):
            raise ValueError(f"person {copy} is not an exact copy")
    return [r for r in rows if r["person"] not in copies], copies


def longer_gap(persons, dates):
    """People with enough days, in either direction, between the enrolment photo (1) and both main test photos (3 and 4)."""
    seconds = CONFIG["pguface"]["longer_gap"]["days"] * 86400
    return [p for p in persons if all((p, n) in dates for n in (1, 3, 4)) and all(abs((dates[p, n] - dates[p, 1]).total_seconds()) >= seconds for n in (3, 4))]


def gaps(persons, dates):
    """Counts only: no date of a single person is published."""
    days = [(dates[p, 3] - dates[p, 1]).total_seconds() / 86400 for p in persons if (p, 1) in dates and (p, 3) in dates]
    return {"people_with_both_dates": len(days), "under_1_hour": sum(abs(d) < 1 / 24 for d in days), "under_1_day": sum(abs(d) < 1 for d in days),
            "under_6_days": sum(abs(d) < 6 for d in days), "enrolment_photo_taken_later": sum(d < 0 for d in days)}


def index_pguface():
    """Find the four photos of each person, write pguface/index.csv, and count. Stops if an image has any other name.

    The paper names the photos img01 to img04. 22 files are spelled 'img 01', 'image 01' or 'im01' instead.
    """
    from PIL import Image

    rows, others, hashes, dates = [], Counter(), defaultdict(list), {}
    for file in sorted((PGUFACE / "extracted").rglob("*")):
        if not file.is_file():
            continue
        if file.suffix.lower() not in {".jpg", ".jpeg", ".png", ".bmp"}:
            others[file.suffix.lower()] += 1
            continue
        match = re.fullmatch(r"(?:img|image|im) ?0([1-4])", file.stem.lower())
        if not match:
            raise ValueError("an image of Pgu-Face has an unexpected name")
        if not re.fullmatch(r"img0[1-4]", file.stem.lower()):
            others["spelling variant"] += 1
        number = re.search(r"\d+", file.parent.name)
        person = f"{int(number.group()):03d}" if number else file.parent.name
        with Image.open(file) as image:
            size, taken = image.size, image.getexif().get_ifd(0x8769).get(0x9003)  # The original capture date only
        key = f"{person}_{match.group(1)}"
        try:
            dates[person, int(match.group(1))] = datetime.strptime(str(taken).strip("\0 "), "%Y:%m:%d %H:%M:%S")
        except ValueError:
            pass
        hashes[hashlib.sha256(file.read_bytes()).hexdigest()].append(key)
        rows.append({"photo_id": key, "person": person, "condition": CONDITIONS[int(match.group(1))],
                     "width": size[0], "height": size[1], "path": file.relative_to(PGUFACE / "extracted").as_posix()})
    if not rows:
        return "not downloaded or not unpacked yet"
    twice = [k for k, n in Counter(r["photo_id"] for r in rows).items() if n > 1]
    if twice:
        raise ValueError(f"{len(twice)} photos have the same person and number")
    rows, copies = without_copies(rows, hashes)
    write_csv(PGUFACE / "index.csv", rows, list(rows[0]))
    persons = sorted({r["person"] for r in rows})
    gap_list = "".join(f"{p}\n" for p in longer_gap(persons, dates)).encode()
    (PGUFACE / "longer_gap.txt").write_bytes(gap_list)  # Never committed
    each = Counter(r["person"] for r in rows)
    return {"photos": len(rows), "people": len(each), "people_with_four_photos": sum(n == 4 for n in each.values()),
            "photos_per_condition": dict(Counter(r["condition"] for r in rows)), "people_removed_as_exact_copies": copies,
            "identical_files_left": sum(len([k for k in v if k.split("_")[0] in each]) > 1 for v in hashes.values()),
            "shorter_side_min_median_max": [min(s := sorted(min(r["width"], r["height"]) for r in rows)), s[len(s) // 2], s[-1]],
            "other_files": dict(others), "time_between_enrolment_and_unshaven_photo": gaps(persons, dates),
            "longer_gap_list": {"people": gap_list.count(b"\n"), "sha256": hashlib.sha256(gap_list).hexdigest()}}


def main():
    task = sys.argv[1]
    if task in ("check", "extract"):
        states = check()
        print({d: dict(Counter(files.values())) for d, files in states.items()}, [n for f in states.values() for n, s in f.items() if s != "ok"])
        if task == "extract":
            print("unpacked:", extract(states))
        return 1 if any(s == "WRONG CHECKSUM" for f in states.values() for s in f.values()) else 0
    if task == "count":
        report = {"checksums": {d: dict(Counter(files.values())) for d, files in check().items()}, "chokepoint": count_chokepoint(), "pguface": index_pguface()}
        (ROOT / "results/public_data.json").write_text(json.dumps(report, indent=2) + "\n", "utf-8", newline="\n")
        print(json.dumps(report, indent=1))
        return 0
    raise ValueError("the task must be check, extract or count")


if __name__ == "__main__":
    sys.exit(run_safely(main))
