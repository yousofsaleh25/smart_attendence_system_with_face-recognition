"""Run the evaluation plan for one model on one set of photos.

    python scripts/run_experiment.py practice senet50
    python scripts/run_experiment.py students senet50 --smoke   one epoch on training photos, no predictions
    python scripts/run_experiment.py students senet50

A student run starts only from a clean commit that is already on the public repository, records its ID, and
continues only with exactly the same code and settings.
"""

import argparse
import hashlib
import json
import subprocess
import sys
import time
from pathlib import Path

import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from attendance.photos import ROOT, WORK, run_safely

CODE = ["src/attendance", "configs/experiment.yaml", "configs/detection.yaml", "configs/pretrained.json", "configs/main.lock.txt",
        "scripts/run_experiment.py"]


def git(*args):
    done = subprocess.run(["git", "-C", str(ROOT), *args], capture_output=True, text=True)
    if done.returncode:
        raise ValueError(f"git {args[0]} failed")
    return done.stdout.strip()


def record_file(photos, model):
    """Where the SHA-256 record of a student run is, for each version of the photo status."""
    return f"results/predictions{photos.removeprefix('students')}_{model}.json"


def code_digest(photos):
    """SHA-256 of everything that can change a prediction: code, settings, packages, splits and usable faces."""
    digest = hashlib.sha256()
    for item in CODE:
        path = ROOT / item
        for file in sorted(path.glob("*.py")) if path.is_dir() else [path]:
            digest.update(file.name.encode() + b"\0" + file.read_bytes().replace(b"\r\n", b"\n") + b"\0")
    digest.update(json.dumps([photos.rows, sorted(photos.detected)], sort_keys=True).encode())
    return digest.hexdigest()


def published_commit():
    """The public commit whose code runs. HEAD may be ahead of it only by the SHA-256 records of version 2."""
    if git("status", "--porcelain"):
        raise ValueError("there are uncommitted changes, and a student run needs a clean commit")
    commit = git("rev-parse", "HEAD")
    public = git("ls-remote", "origin", "refs/heads/main").split()[:1]
    if public == [commit]:
        return commit
    records = {record_file("students_v2", model) for model in ("senet50", "lvface_b")}
    if public:
        git("merge-base", "--is-ancestor", public[0], commit)
        changed = set(git("diff", "--name-only", public[0], commit).splitlines())
        if changed and changed <= records:
            return public[0]
    raise ValueError("this commit is not on the public repository yet")


def prepare(name, model):
    from attendance.backbones import BACKBONES
    from attendance.dataset import open_photos
    from attendance.training import Trainer

    config = yaml.safe_load((ROOT / "configs/experiment.yaml").read_text("utf-8"))
    crops = yaml.safe_load((ROOT / "configs/detection.yaml").read_text("utf-8"))["crops"]
    photos = open_photos(name)
    return Trainer(BACKBONES[model], photos, config), crops


def smoke(trainer):
    """One epoch in each mode on the training photos of fold 1. Shows loss, memory and time only."""
    import torch

    from attendance.splits import outer_split

    train = outer_split(trainer.photos.rows, 1)[0]
    trainer.plain()
    for mode, settings in trainer.config["modes"].items():
        for setting in settings:
            torch.cuda.reset_peak_memory_stats()
            started = time.time()
            loss = trainer.train(mode, setting, train, trainer.photos.label, trainer.config["seeds"]["main"], [1])[0]
            torch.cuda.synchronize()
            print(f"smoke run, {mode}, {setting}: {len(train)} photos, loss {loss:.2e}, "
                  f"{time.time() - started:.1f} s, peak {torch.cuda.max_memory_allocated() / 2**20:.0f} MB")


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("photos", choices=["practice", "students", "students_v2"])
    parser.add_argument("model", choices=["senet50", "lvface_b"])
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    from attendance.experiment import Experiment, write_whole

    students = args.photos != "practice"
    if students and not args.smoke:
        commit = published_commit()
    trainer, crops = prepare(args.photos, args.model)
    if args.smoke:
        smoke(trainer)
        return 0
    digest = code_digest(trainer.photos)
    if students and args.model == "lvface_b":
        # Only after model A is finished, and with exactly the code and settings that A used.
        first = WORK / "runs" / args.photos / "senet50/run.json"
        if not (ROOT / record_file(args.photos, "senet50")).exists() or json.loads(first.read_text("utf-8"))["code_sha256"] != digest:
            raise ValueError("model B needs a finished run of model A with the same code and settings")
    # Practice runs of changed code get a new folder. A student run has one folder and refuses changed code.
    folder = WORK / "runs" / args.photos / (args.model if students else f"{args.model}_{digest[:12]}")
    record = folder / "run.json"
    if students and record.exists():
        if json.loads(record.read_text("utf-8"))["code_sha256"] != digest:
            raise ValueError("the code or settings changed since this run started, so it cannot continue")
    elif not record.exists():
        write_whole(record, json.dumps({"photos": args.photos, "model": args.model, "code_sha256": digest,
                                        "commit": commit if students else git("rev-parse", "HEAD")}).encode())
    started = time.time()
    counts = Experiment(trainer, folder, crops, log=lambda line: print(f"{time.strftime('%H:%M:%S')} {line}", flush=True)).run()
    print(f"finished in {(time.time() - started) / 60:.1f} minutes: {counts}")
    return 0


if __name__ == "__main__":
    sys.exit(run_safely(main))
