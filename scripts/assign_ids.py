"""Give students S01 to S25 in random order, and each photo an ID such as S01_P1.

Writes private/student_map.csv and private/photo_map.csv, which are never committed. The order comes
from the operating system's random source, so there is no seed that could be used to rebuild it.
Refuses to run twice, because new IDs would break every file that uses the old ones.
"""

import secrets
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from attendance.photos import PHOTO_MAP, PRIVATE, read_csv, run_safely, write_csv


def main():
    student_map = PRIVATE / "student_map.csv"
    if PHOTO_MAP.exists() or student_map.exists():
        print("FAILED IDs already exist and must not change")
        return 1
    photos = defaultdict(list)
    for row in read_csv(PRIVATE / "photo_index.csv"):
        photos[row["path"].split("/")[1]].append(row)
    random = secrets.SystemRandom()
    folders = random.sample(sorted(photos), len(photos))
    students, rows = [], []
    for number, folder in enumerate(folders, 1):
        student = f"S{number:02d}"
        students.append({"student_id": student, "folder": folder})
        for index, row in enumerate(random.sample(photos[folder], len(photos[folder])), 1):
            rows.append({"photo_id": f"{student}_P{index}", "student_id": student, "path": row["path"],
                         "sha256": row["sha256"]})
    write_csv(student_map, students, ["student_id", "folder"])
    write_csv(PHOTO_MAP, rows, ["photo_id", "student_id", "path", "sha256"])
    print(f"Assigned {len(students)} student IDs and {len(rows)} photo IDs")
    return 0


if __name__ == "__main__":
    sys.exit(run_safely(main))
