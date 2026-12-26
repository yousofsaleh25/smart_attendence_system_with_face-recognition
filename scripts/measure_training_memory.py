"""Save the peak GPU memory of training, from the one-epoch smoke run: loss, time and memory for each setting, no accuracy.

    python scripts/measure_training_memory.py students senet50     into results/training_memory_senet50.json
"""

import contextlib
import io
import json
import re
import sys

import run_experiment
from attendance.photos import ROOT, run_safely


def main():
    name, model = sys.argv[1:3]
    trainer, _ = run_experiment.prepare(name, model)
    text = io.StringIO()
    with contextlib.redirect_stdout(text):
        run_experiment.smoke(trainer)
    peaks = {}
    for line in text.getvalue().splitlines():
        found = re.fullmatch(r"smoke run, (\w+), (\{.*\}): \d+ photos, loss (\S+), \S+ s, peak (\d+) MB", line)
        if not float(found[3]) < float("inf"):
            raise ValueError("a loss is not finite")
        peaks[found[1]] = max(peaks.get(found[1], 0), int(found[4]))
    report = {"photos": name, "model": model, "batch": trainer.config["training"]["batch"], "training_peak_memory_mb": peaks}
    if name == "students":
        (ROOT / f"results/training_memory_{model}.json").write_text(json.dumps(report, indent=2) + "\n", "utf-8", newline="\n")
    print(json.dumps(report))
    return 0


if __name__ == "__main__":
    sys.exit(run_safely(main))
