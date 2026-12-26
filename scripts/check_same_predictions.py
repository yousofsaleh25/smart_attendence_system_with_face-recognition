"""After a change of the code: does version 1 still give exactly the recorded predictions of a model?

    python scripts/check_same_predictions.py senet50

Trains again into a separate folder and compares every file with the SHA-256 record of the original run. The original
files are only read. Choice files are compared without their random value. No accuracy is shown.
"""

import hashlib
import json
import sys
import time

from run_experiment import code_digest, prepare, record_file

from attendance.experiment import Experiment
from attendance.photos import ROOT, WORK, run_safely


def main():
    model = sys.argv[1]
    trainer, crops = prepare("students", model)
    original = WORK / "runs/students" / model
    again = WORK / "runs/check_v1" / f"{model}_{code_digest(trainer.photos)[:12]}"
    started = time.time()
    Experiment(trainer, again, crops, log=lambda line: None).run()
    record = json.loads((ROOT / record_file("students", model)).read_text("utf-8"))["sha256"]
    plain = lambda path: {k: v for k, v in json.loads(path.read_text("utf-8")).items() if k != "salt"}
    counts = {}
    for name, digest in record.items():
        part = name.split("/")[0]
        if hashlib.sha256((original / name).read_bytes()).hexdigest() != digest:
            raise ValueError(f"the original {name} changed")
        equal = plain(again / name) == plain(original / name) if part == "choices" else hashlib.sha256((again / name).read_bytes()).hexdigest() == digest
        right, total = counts.get(part, (0, 0))
        counts[part] = right + equal, total + 1
    print(f"{model}, {(time.time() - started) / 60:.1f} minutes. Identical files: " + ", ".join(f"{p} {a} of {b}" for p, (a, b) in counts.items()))
    return 0 if all(a == b for a, b in counts.values()) else 1


if __name__ == "__main__":
    sys.exit(run_safely(main))
