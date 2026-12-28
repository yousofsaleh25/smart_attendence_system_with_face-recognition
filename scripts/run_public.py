"""Run one pretrained model on the public datasets, or model C on the student photos, and save scores without counting errors.

    python scripts/run_public.py practice A     imitation datasets made from public FEI photos; may run at any time
    python scripts/run_public.py public A       Pgu-Face and ChokePoint; also with B and C
    python scripts/run_public.py students C     C without training, with the folds of the student experiment
    python scripts/run_public.py record         SHA-256 of all saved files, results/public/predictions.json

Except for practice, it starts only if docs/public_plan.md is marked as approved, everything is committed, and the commit is on
the public repository. It continues only with the same code, settings and detections. No accuracy or threshold is shown.
"""

import hashlib
import json
import re
import sys
import time
from pathlib import Path

import yaml

sys.path[:0] = [str(Path(__file__).resolve().parents[1] / "src"), str(Path(__file__).resolve().parent)]
from attendance.experiment import check_predictions, write_scores, write_whole
from attendance.photos import ROOT, WORK, run_safely
from publicsets.data import ROOTS
from run_experiment import git

CODE = ["src/attendance", "src/publicsets", "configs/public.yaml", "configs/adaface.json", "configs/pretrained.json", "configs/detection.yaml",
        "configs/experiment.yaml", "configs/main.lock.txt", "configs/main_linux.lock.txt", "splits/photos_v1.csv", "splits/photo_status_v1.csv", "splits/photo_status_v2.csv",
        "scripts/run_public.py", "scripts/detect_public.py"]
RECORD = "results/public/predictions.json"
RUNS = {"public": "ABC", "students": "C"}


def digest_of(kind):
    """SHA-256 of all code, settings and saved detections that can change a score."""
    files = [f for item in CODE for f in (sorted((ROOT / item).glob("*.py")) if (ROOT / item).is_dir() else [ROOT / item])]
    if kind != "students":
        prefix = "practice_" if kind == "practice" else ""
        files += [f for name in ("pguface", "chokepoint") for f in sorted((ROOTS[prefix + name] / "detections").glob("*.csv"))]
        files += [ROOTS[prefix + "pguface"] / name for name in ("index.csv", "longer_gap.txt")]
    digest = hashlib.sha256()
    for file in files:
        digest.update(file.name.encode() + b"\0" + hashlib.sha256(file.read_bytes().replace(b"\r\n", b"\n")).digest())
    return digest.hexdigest()


def approved_commit():
    """The public commit whose code runs, or an error with the reason why nothing may run yet."""
    plan = (ROOT / "docs/public_plan.md").read_text("utf-8")
    if not re.search(r"^Status: \*\*approved by the user on \d{4}-\d\d-\d\d", plan, re.MULTILINE):
        raise ValueError("docs/public_plan.md is not marked as approved")
    if git("status", "--porcelain"):
        raise ValueError("there are uncommitted changes")
    commit = git("rev-parse", "HEAD")
    public = git("ls-remote", "origin", "refs/heads/main").split()[:1]
    if public != [commit]:
        # HEAD may be ahead only by the record of the saved files, which is committed before scoring.
        if not public or git("merge-base", commit, public[0]) != public[0] or git("diff", "--name-only", public[0], commit) != RECORD:
            raise ValueError("this commit is not on the public repository yet")
    return public[0]


def without_training(photos, letter):
    """The 'no training' condition of the student experiment: each photo is tested against the mean of the training photos."""
    from attendance.splits import FOLDS, outer_split
    from attendance.training import Trainer
    from publicsets.models import MODELS

    trainer = Trainer(MODELS[letter], photos, yaml.safe_load((ROOT / "configs/experiment.yaml").read_text("utf-8")))
    scores = {}
    for t in range(1, FOLDS + 1):
        train, held = outer_split(photos.rows, t)
        head = trainer.first_head([p for p in train if p in photos.detected], photos.label)
        scores |= {p: s.tolist() for p, s in zip(*trainer.predict("frozen", held, head))}
    check_predictions("without training", scores, photos.detected, len(photos.people))
    return scores


def record():
    report = {"scores": "not calculated yet", "runs": {}}
    for kind, letters in RUNS.items():
        for letter in letters:
            folder = WORK / "runs" / f"public_{kind}" / letter
            run = json.loads((folder / "run.json").read_text("utf-8"))
            if run["code_sha256"] != digest_of(kind) or not run.get("finished"):
                raise ValueError(f"{kind} {letter} is unfinished, or its code or settings changed")
            files = sorted(f for f in folder.rglob("*") if f.is_file() and f.name != "run.json")
            report["runs"][f"{kind}_{letter}"] = {**run, "sha256": {f.relative_to(folder).as_posix(): hashlib.sha256(f.read_bytes()).hexdigest() for f in files}}
    write_whole(ROOT / RECORD, (json.dumps(report, indent=2) + "\n").encode())
    print({k: len(v["sha256"]) for k, v in report["runs"].items()}, "files recorded")


def main():
    kind = sys.argv[1]
    if kind == "record":
        record()
        return 0
    letter = sys.argv[2]
    if kind != "practice" and letter not in RUNS[kind]:
        raise ValueError(f"model {letter} is not part of the plan for {kind}")
    commit = git("rev-parse", "HEAD") if kind == "practice" else approved_commit()
    digest = digest_of(kind)
    folder = WORK / "runs" / f"public_{kind}" / (f"{letter}_{digest[:12]}" if kind == "practice" else letter)
    run = folder / "run.json"
    if run.exists() and json.loads(run.read_text("utf-8"))["code_sha256"] != digest:
        raise ValueError("the code, settings or detections changed since this run started")
    write_whole(run, json.dumps({"model": letter, "code_sha256": digest, "commit": commit}).encode())
    started = time.time()
    if kind == "students":
        from attendance.dataset import open_photos

        for name in ("students", "students_v2"):
            photos = open_photos(name)
            scores = without_training(photos, letter)
            write_scores(folder / f"{name}.csv", photos.people, sorted(scores), [scores[p] for p in sorted(scores)])
    else:
        from publicsets import predict
        from publicsets.models import Embedder

        embedder, prefix = Embedder(letter), "practice_" if kind == "practice" else ""
        predict.pguface(ROOTS[prefix + "pguface"], embedder, folder)
        print(f"{letter}: Pgu-Face saved, {(time.time() - started) / 60:.1f} minutes", flush=True)
        predict.chokepoint(ROOTS[prefix + "chokepoint"], embedder, folder)
    write_whole(run, json.dumps({"model": letter, "code_sha256": digest, "commit": commit, "finished": True}).encode())
    print(f"{letter}: finished, {(time.time() - started) / 60:.1f} minutes")
    return 0


if __name__ == "__main__":
    sys.exit(run_safely(main))
