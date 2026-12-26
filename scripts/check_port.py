"""Compare the PyTorch SENet50 with the original in Keras, on the same input, stage by stage.

    <main python>             scripts/check_port.py input     save the input array
    <keras_ref_linux python>  scripts/check_port.py keras     run the old Keras model on it, in Ubuntu
    <main python>             scripts/check_port.py compare   run PyTorch, compare, write results/port_check.json

The input is random values and crops of public practice faces, prepared exactly as for training.
"""

import json
import os
import sys
from pathlib import Path

import numpy as np

sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parents[1]
WORK = Path(os.environ.get("ATTENDANCE_WORK", "D:/attendance_work"))
FILES = WORK / "port"
STAGES = ["pool1", "stage2", "stage3", "stage4", "stage5", "embedding"]
RANDOM, FACES, LIMIT = 4, 24, 0.9999


def save_input():
    sys.path.insert(0, str(ROOT / "src"))
    from attendance.backbones import BACKBONES
    from attendance.dataset import open_photos

    photos, backbone = open_photos("practice"), BACKBONES["senet50"]
    chosen = sorted(photos.detected)[:: max(1, len(photos.detected) // FACES)][:FACES]
    faces = backbone.prepare([photos.crop(p, backbone.crop) for p in chosen]).numpy()
    noise = np.random.default_rng(0).uniform(-128, 128, (RANDOM, *faces.shape[1:])).astype(np.float32)
    FILES.mkdir(exist_ok=True)
    np.save(FILES / "input.npy", np.concatenate([noise, faces]))
    print(f"Saved {RANDOM} random inputs and {len(faces)} public face crops")
    return 0


def run_keras():
    os.environ |= {"CUDA_VISIBLE_DEVICES": "-1", "TF_CPP_MIN_LOG_LEVEL": "3"}
    import tensorflow as tf

    sys.path.insert(0, str(ROOT / "Smart_Attendence_System"))
    import models

    record = json.loads((ROOT / "configs/pretrained.json").read_text("utf-8"))["senet50"]
    net = models.SENET50(include_top=False, weights=None, input_shape=(224, 224, 3), pooling="avg")
    net.load_weights(str(WORK / "weights" / record["file"]))
    # The output of a stage is the input of the first layer of the next one.
    taps = [net.get_layer(f"conv{n}_1_1x1_reduce").input for n in (2, 3, 4, 5)] + [net.get_layer("avg_pool").input, net.output]
    x = np.load(FILES / "input.npy").transpose(0, 2, 3, 1)
    outputs = tf.keras.Model(net.input, taps).predict(x, batch_size=8, verbose=0)
    for stage, value in zip(STAGES, outputs):
        np.save(FILES / f"keras_{stage}.npy", value.transpose(0, 3, 1, 2) if value.ndim == 4 else value)
    print("Saved the Keras outputs:", {s: list(v.shape) for s, v in zip(STAGES, outputs)})
    return 0


def compare():
    sys.path.insert(0, str(ROOT / "src"))
    import torch

    from attendance.backbones import BACKBONES
    from attendance.repeatable import make_repeatable

    make_repeatable()
    x, report = torch.from_numpy(np.load(FILES / "input.npy")), {"devices": {}}
    for device in ("cpu", "cuda"):
        model, stages = BACKBONES["senet50"].build(device), {s: [] for s in STAGES}
        with torch.inference_mode():
            for part in x.split(8):
                value = model.stem(part.to(device))
                stages["pool1"].append(value.cpu())
                for n in (2, 3, 4, 5):
                    value = getattr(model, f"stage{n}")(value)
                    stages[f"stage{n}"].append(value.cpu())
                stages["embedding"].append(model(part.to(device)).cpu())
        result = {}
        for stage in STAGES:
            ours, theirs = torch.cat(stages[stage]).double(), torch.from_numpy(np.load(FILES / f"keras_{stage}.npy")).double()
            if ours.shape != theirs.shape:
                raise ValueError(f"{stage} has another shape than in Keras")
            difference = (ours - theirs).abs()
            result[stage] = {"largest_difference": float(difference.max()), "largest_value": float(theirs.abs().max()),
                             "largest_relative_difference": float((difference.flatten(1).norm(dim=1) / theirs.flatten(1).norm(dim=1)).max()),
                             "lowest_cosine": float(torch.nn.functional.cosine_similarity(ours.flatten(1), theirs.flatten(1)).min())}
        cosine = torch.nn.functional.cosine_similarity(ours, theirs)
        report["devices"][device] = {"lowest_cosine_random": float(cosine[:RANDOM].min()),
                                     "lowest_cosine_faces": float(cosine[RANDOM:].min()), "stages": result}
    report = {"random_inputs": RANDOM, "face_crops": len(x) - RANDOM, "limit": LIMIT, "reference": "Keras, TensorFlow 2.10.1, Ubuntu, CPU",
              "parameters": sum(p.numel() for p in model.parameters()),
              "passed": all(min(d["lowest_cosine_random"], d["lowest_cosine_faces"]) >= LIMIT for d in report["devices"].values()), **report}
    (ROOT / "results/port_check.json").write_text(json.dumps(report, indent=2) + "\n", "utf-8", newline="\n")
    print(json.dumps(report, indent=1))
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    sys.exit({"input": save_input, "keras": run_keras, "compare": compare}[sys.argv[1]]())
