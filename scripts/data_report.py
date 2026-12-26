"""Write results/data_summary.json and docs/data_report.md, so that no number in the report is typed by hand.

Reads the published splits and, for face sizes, private/detections.csv. Writes totals only, never a name.
"""

import json
import statistics
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from attendance.photos import PRIVATE, ROOT, read_csv, run_safely
from attendance.splits import FOLDS, inner_splits, outer_split

SIZES = (64, 32, 24, 16)  # The face sizes of the smaller-faces test in docs/evaluation_plan.md.

REPORT = """# Data report

Written by `scripts/data_report.py` from `splits/` and local detection records. It contains no names. Numbers are also in
`results/data_summary.json`. No face recognition model had run on the photos in this study when it was written.

## Photos

- **{photos} photos of {students} students,** all male.
  Photos per student: {per_student}. Excluded photos: {excluded}.
- The files hold no camera or date information. Filenames carry two dates, in March and April 2022, and no student has
  photos from both. These may be sending dates, not the dates the photos were taken.
- **The number of occasions is unknown.** We do not know whether a student's photos were taken on one day or on several.
  Test photos may share a day, clothes, place and light with training photos, so accuracy may be higher than it would
  be on a new day.

## How the photos were checked

- One person looked at all the photos and reported no problems overall. No separate answer was recorded for each photo
  or pair, so a mistake could have been missed. There was no second checker.
- Software ranked all {pairs} pairs of photos by how alike the whole pictures are, without a face recognition model. Only
  the pair ranked most alike, S15_P3 and S15_P4, was asked about separately. The checker said that it is the same shot.
- **Near-duplicates:** {duplicate_pairs} pair, which is kept in one fold. No files are identical. Others may remain.

## Faces

- MTCNN found a face in {detected} of {photos} photos. {several} photos have more than one face, and there the largest was used.
  No wrong face was reported.
- The longer side of the face box is {face_min} to {face_max} pixels, with a median of {face_median}.
- For the smaller-faces test, the number of photos whose face is large enough: {at_least}.

## Splits

Five folds, made with seed 42. Each photo is tested once, near-duplicates share a fold, and a student's other photos are
in different folds.

| Test fold | Test photos | Students tested | Training photos | Training photos per student |
|---|---|---|---|---|
{fold_rows}

Settings are chosen inside the training folds, where each student has {inner_min} to {inner_max} photos to train on. Photos
kept in training during this step because their student would otherwise have had none: {kept}.

`tests/test_splits.py` checks these rules on the real files, and shows on invented data that broken splits are noticed.

## What this means for the results

- With {photos} photos, one photo is worth {one_photo} percentage points of accuracy, so small differences mean little.
- Not every student is tested in every fold. Results per student rest on 3 to 5 photos each.
- All conclusions are limited to these 25 male students and to photos like these. The photos do not show how well a
  system would work in a classroom.
"""


def spread(values):
    return f"{min(values)} to {max(values)}" if min(values) != max(values) else str(min(values))


def main():
    rows = read_csv(ROOT / "splits/photos_v1.csv")
    status = {r["photo_id"]: r["status"] for r in read_csv(ROOT / "splits/photo_status_v1.csv")}
    found = {r["photo_id"]: r for r in read_csv(PRIVATE / "detections.csv")}
    detected = {p for p, s in status.items() if s == "ok"}
    student = {r["photo_id"]: r["student_id"] for r in rows}
    per_student = Counter(student.values())
    faces = [max(float(found[p]["x2"]) - float(found[p]["x1"]), float(found[p]["y2"]) - float(found[p]["y1"])) for p in detected]
    groups = Counter(r["duplicate_group"] for r in rows)

    folds, inner, kept = [], [], 0
    for fold in range(1, FOLDS + 1):
        train, test = outer_split(rows, fold)
        folds.append({"fold": fold, "test_photos": len(test), "test_students": len({student[p] for p in test}),
                      "training_photos": len(train),
                      "training_photos_per_student": spread(Counter(student[p] for p in train if p in detected).values())})
        for validation, inner_train, held in inner_splits(rows, fold, detected):
            inner += Counter(student[p] for p in inner_train if p in detected).values()
            kept += sum(int(r["fold"]) == validation and r["photo_id"] in inner_train for r in rows)

    summary = {
        "photos": len(status), "usable_photos": len(rows), "students": len(per_student),
        "students_by_photo_count": dict(sorted(Counter(per_student.values()).items(), reverse=True)),
        "status": dict(Counter(status.values())),
        "photos_with_several_faces": sum(int(r["faces_found"]) > 1 for r in found.values()),
        "face_longer_side_px": {"min": round(min(faces)), "median": round(statistics.median(faces)), "max": round(max(faces))},
        "photos_with_face_at_least_px": {str(s): sum(f >= s for f in faces) for s in SIZES},
        "duplicate_pairs": sum(n * (n - 1) // 2 for n in groups.values()), "folds": folds,
        "inner_training_photos_per_student": {"min": min(inner), "max": max(inner)}, "photos_kept_in_inner_training": kept,
    }
    (ROOT / "results/data_summary.json").write_text(json.dumps(summary, indent=2) + "\n", "utf-8", newline="\n")
    size, n = summary["face_longer_side_px"], len(status)
    text = REPORT.format(
        photos=n, students=len(per_student), excluded=n - len(rows) or "none", pairs=f"{n * (n - 1) // 2:,}",
        per_student=", ".join(f"{k} for {c} students" for k, c in summary["students_by_photo_count"].items()),
        duplicate_pairs=summary["duplicate_pairs"], detected=sum(int(r["faces_found"]) > 0 for r in found.values()),
        several=summary["photos_with_several_faces"], face_min=size["min"], face_max=size["max"], face_median=size["median"],
        at_least=", ".join(f"{c} at {s} pixels" for s, c in summary["photos_with_face_at_least_px"].items()),
        fold_rows="\n".join("| " + " | ".join(str(v) for v in f.values()) + " |" for f in folds),
        inner_min=min(inner), inner_max=max(inner), kept=kept, one_photo=round(100 / len(rows), 1))
    (ROOT / "docs/data_report.md").write_text(text, "utf-8", newline="\n")
    print(json.dumps(summary, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(run_safely(main))
