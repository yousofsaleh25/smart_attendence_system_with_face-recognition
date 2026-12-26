"""Measure speed and test memory as docs/evaluation_plan.md says: batch of 1, 20 warm-up runs, 200 timed runs.

    python scripts/measure_speed.py practice senet50

Detection includes reading nothing from disk: the photos are already in memory. Recognition is everything from the photo
and the face box to the 25 scores: cropping, normalisation, backbone and head. The time does not depend on the
training mode, because both modes run the same layers. No prediction is saved or shown.
"""

import json
import sys
import time
from itertools import cycle, islice
from pathlib import Path

import numpy as np
import torch
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from attendance.faces import build_detector, detect, make_crops
from attendance.photos import ROOT, run_safely
from run_experiment import prepare

WARM_UP, RUNS = 20, 200


def timed(items, step):
    times = []
    for item in islice(cycle(items), WARM_UP + RUNS):
        torch.cuda.synchronize()
        started = time.perf_counter()
        step(item)
        torch.cuda.synchronize()
        times.append(1000 * (time.perf_counter() - started))
    times = times[WARM_UP:]
    return {"median_ms": round(float(np.median(times)), 2), "p95_ms": round(float(np.percentile(times, 95)), 2), "runs": len(times)}


def main():
    name, model = sys.argv[1:3]
    trainer, crop_settings = prepare(name, model)
    photos, settings = trainer.photos, yaml.safe_load((ROOT / "configs/detection.yaml").read_text("utf-8"))
    chosen = sorted(photos.detected)[::4][:25]
    images = {p: photos.original(p) for p in chosen}
    detector = build_detector(settings["detector"])
    head = trainer.first_head([r["photo_id"] for r in photos.rows if r["photo_id"] in photos.detected], photos.label)

    def recognise(p):
        crop = make_crops(images[p], photos.faces[p], crop_settings)[trainer.backbone.crop]
        with torch.no_grad():
            return trainer.logits(trainer.model.late(trainer.model.early(trainer.tensor([crop]))), head).cpu()

    detection = timed(chosen, lambda p: detect(detector, images[p]))
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    recognition = timed(chosen, recognise)
    report = {"photos": name, "model": model, "gpu": torch.cuda.get_device_name(0), "different_photos": len(chosen), "warm_up_runs": WARM_UP,
              "detection_on": settings["detector"].get("device", "cpu"), "detection": detection, "recognition": recognition,
              "test_peak_memory_mb": round(torch.cuda.max_memory_allocated() / 2**20)}
    if name == "students":
        (ROOT / f"results/speed_{model}.json").write_text(json.dumps(report, indent=2) + "\n", "utf-8", newline="\n")
    print(json.dumps(report, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(run_safely(main))
