"""Check one environment and its pretrained model, and save the evidence in results/env.json.

Run once in each environment. Each run replaces only its own section of the file:
    <main python>       scripts/check_env.py main
    <keras_ref python>  scripts/check_env.py keras_ref

Uses random input only, never student photos. Exit code 1 means that a check failed.
Large files are read from D:\\attendance_work, or from the folder in ATTENDANCE_WORK.
"""

import argparse
import hashlib
import json
import os
import platform
import subprocess
import sys
from datetime import datetime, timezone
from importlib.metadata import version
from pathlib import Path

sys.dont_write_bytecode = True  # Importing old or third-party code must not write into its folder.

ROOT = Path(__file__).resolve().parents[1]
WORK = Path(os.environ.get("ATTENDANCE_WORK", "D:/attendance_work"))
OLD = ROOT / "Smart_Attendence_System"
PRETRAINED = json.loads((ROOT / "configs/pretrained.json").read_text("utf-8"))
SEED = 0


def verify_file(key):
    """Compare a downloaded file with the size and SHA-256 recorded in configs/pretrained.json."""
    record = PRETRAINED[key]
    path = WORK / "weights" / record["file"]
    digest = hashlib.sha256()
    with open(path, "rb") as stream:
        while block := stream.read(1 << 20):
            digest.update(block)
    return path, path.stat().st_size == record["bytes"] and digest.hexdigest() == record["sha256"]


def check_main():
    import numpy as np
    import torch

    checks, info = {}, {"packages": {p: version(p) for p in ("torch", "torchvision", "timm", "numpy", "pillow",
                                                           "opencv-python-headless")}}
    checks["CUDA is available"] = torch.cuda.is_available()
    if not checks["CUDA is available"]:
        return checks, info
    device = torch.device("cuda")
    query = ["nvidia-smi", "--query-gpu=name,driver_version,memory.total", "--format=csv,noheader"]
    name, driver, memory = subprocess.run(query, capture_output=True, text=True).stdout.strip().split(", ")
    info["gpu"] = {"name": name, "driver": driver, "memory": memory, "cuda": torch.version.cuda,
                   "cudnn": torch.backends.cudnn.version(), "bf16": torch.cuda.is_bf16_supported()}

    # A small network, so that a GPU result can be compared with the same step on the CPU.
    def step(where):
        torch.manual_seed(SEED)
        net = torch.nn.Sequential(torch.nn.Conv2d(3, 16, 3, 2, 1), torch.nn.BatchNorm2d(16), torch.nn.ReLU(),
                                  torch.nn.AdaptiveAvgPool2d(1), torch.nn.Flatten(), torch.nn.Linear(16, 25))
        x, y = torch.randn(8, 3, 112, 112), torch.randint(0, 25, (8,))
        net.to(where)
        loss = torch.nn.functional.cross_entropy(net(x.to(where)), y.to(where))
        loss.backward()
        return loss.item(), torch.cat([p.grad.flatten() for p in net.parameters()]).cpu()

    torch.cuda.reset_peak_memory_stats()
    (gpu_loss, gpu_grad), (cpu_loss, cpu_grad) = step(device), step("cpu")
    difference = (gpu_grad - cpu_grad).abs().max().item()
    info["forward_backward"] = {"gpu_loss": gpu_loss, "cpu_loss": cpu_loss, "max_gradient_difference": difference,
                                "peak_memory_mb": round(torch.cuda.max_memory_allocated() / 2**20, 1)}
    checks["forward and backward pass on the GPU matches the CPU"] = (
        bool(gpu_grad.isfinite().all()) and abs(gpu_loss - cpu_loss) < 1e-4 and difference < 1e-4)

    # LVFace-B
    record = PRETRAINED["lvface_b"]
    repo = WORK / "repos" / "LVFace"
    git = lambda *a: subprocess.run(["git", "-C", str(repo), *a], capture_output=True, text=True).stdout.strip()
    checks["LVFace code is the pinned commit, unmodified"] = (
        git("rev-parse", "HEAD") == record["code_commit"] and not git("status", "--porcelain"))
    path, checks["LVFace-B file matches the published SHA-256"] = verify_file("lvface_b")
    sys.path.insert(0, str(repo))
    from backbones import get_model

    state = torch.load(path, map_location="cpu", weights_only=True)
    model = get_model(record["architecture"], fp16=False)
    keys = model.load_state_dict(state, strict=False)
    checks["LVFace-B loads with weights_only=True"] = True
    checks["LVFace-B has no missing or unexpected weights"] = not keys.missing_keys and not keys.unexpected_keys
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    model.eval().to(device)
    generator = torch.Generator().manual_seed(SEED)
    x = (torch.rand(4, 3, 112, 112, generator=generator) * 2 - 1).to(device)
    with torch.inference_mode():
        first, second = model(x), model(x)
    norms = first.float().norm(dim=1)
    info["lvface_b"] = {
        "parameters": sum(p.numel() for p in model.parameters()), "tensors_in_file": len(state),
        "missing": keys.missing_keys, "unexpected": keys.unexpected_keys,
        "input_shape": list(x.shape), "output_shape": list(first.shape), "output_dtype": str(first.dtype),
        "embedding_norms": [round(v, 3) for v in norms.tolist()],
        "peak_memory_mb": round(torch.cuda.max_memory_allocated() / 2**20, 1),
    }
    checks["LVFace-B runs on the GPU: 4 finite, repeatable 512-value embeddings"] = (
        list(first.shape) == [4, 512] and bool(first.isfinite().all()) and bool(norms.min() > 0)
        and bool(np.array_equal(first.cpu().numpy(), second.cpu().numpy())))
    return checks, info


def check_keras_ref():
    os.environ |= {"CUDA_VISIBLE_DEVICES": "-1", "TF_CPP_MIN_LOG_LEVEL": "2", "KERAS_HOME": str(WORK / "cache/keras")}
    import h5py
    import numpy as np

    checks, info = {}, {"packages": {p: version(p) for p in ("tensorflow-cpu", "keras", "keras-applications", "numpy",
                                                           "protobuf", "h5py")}}
    path, checks["SENet50 file matches the recorded SHA-256"] = verify_file("senet50")

    text = lambda value: value.decode() if isinstance(value, bytes) else value

    def tensors(group):
        """Read weights as "layer | weight". The files name their scopes differently, but not these two parts."""
        found = {}
        for layer in map(text, group.attrs["layer_names"]):
            for name in map(text, group[layer].attrs["weight_names"]):
                found[f"{layer} | {name.rsplit('/', 1)[1]}"] = group[layer][name][()]
        return found

    # These comparisons read the files only, so they still count if TensorFlow cannot start.
    with h5py.File(path, "r") as stream:
        original = tensors(stream["model_weights"] if "model_weights" in stream else stream)
    with h5py.File(OLD / "Final_Model/model.h5", "r") as stream:
        saved = tensors(stream["model_weights"])
        config = json.loads(stream.attrs["model_config"])["config"]["layers"]
        training = json.loads(stream.attrs["training_config"])
    shared = original.keys() & saved.keys()
    differences = [float(np.abs(original[k] - saved[k]).max()) for k in shared if original[k].shape == saved[k].shape]
    changed = sorted(k for k in shared if not np.array_equal(original[k], saved[k]))
    dense = [layer["config"] for layer in config if layer["class_name"] == "Dense"]
    script = (OLD / "add_students.py").read_text("utf-8")
    labels = np.loadtxt(OLD / "Final_Model/y_train.csv")
    old = info["old_model"] = {
        "backbone_tensors_total": len(original), "backbone_tensors_compared": len(shared),
        "backbone_tensors_that_differ": len(changed), "largest_difference": max(differences, default=None),
        "dense_units": [layer["units"] for layer in dense],
        "dropout_rates": [layer["config"]["rate"] for layer in config if layer["class_name"] == "Dropout"],
        "backbone_layers_trainable": sum(bool(layer["config"].get("trainable")) for layer in config
                                         if layer["class_name"] in ("Conv2D", "BatchNormalization")),
        "loss": training["loss"], "optimizer": training["optimizer_config"]["class_name"],
        "training_faces": int(labels.size), "training_students": int(np.unique(labels).size),
    }
    checks["Final_Model backbone weights are identical to the original weights"] = (
        len(original) > 0 and shared == original.keys() and not changed)
    checks["old model: dense layers of 512, 128 and 25 on a frozen backbone"] = (
        old["dense_units"] == [512, 128, 25] and old["backbone_layers_trainable"] == 0
        and {k.split(" | ")[0] for k in saved.keys() - original.keys()} == {layer["name"] for layer in dense})
    checks["old model: trained on 112 faces of 25 students"] = labels.size == 112 and np.unique(labels).size == 25
    checks["old training code: watches training accuracy and has no validation data"] = (
        "monitor='accuracy'" in script and "validation" not in script)

    # Everything below needs TensorFlow. If Windows blocks it, record that as a failure and stop here.
    running = ("TensorFlow starts", "SENet50 has no missing or unexpected weights",
               "every loaded weight equals the file, by name", "SENet50 runs on the CPU: 4 finite 2048-value embeddings",
               "Final_Model backbone gives the same embeddings as the original")
    checks.update(dict.fromkeys(running, False))
    try:
        import tensorflow as tf
    except ImportError as error:
        info["tensorflow_error"] = str(error)
        return checks, info
    checks["TensorFlow starts"] = True
    checks["TensorFlow runs on the CPU only"] = not tf.config.list_physical_devices("GPU")

    sys.path.insert(0, str(OLD))
    import models  # The old system's own definition, imported without changing it.

    net = models.SENET50(include_top=False, weights=None, input_shape=(224, 224, 3), pooling="avg")
    net.load_weights(str(path))
    # load_weights goes by position, so also compare every tensor by name with the file.
    loaded = {f"{layer.name} | {w.name.rsplit('/', 1)[1]}": w.numpy() for layer in net.layers for w in layer.weights}
    checks[running[1]] = original.keys() == loaded.keys()
    checks[running[2]] = checks[running[1]] and all(np.array_equal(original[k], loaded[k]) for k in loaded)

    x = np.random.default_rng(SEED).uniform(-128, 128, (4, 224, 224, 3)).astype("float32")
    embedding = net.predict(x, verbose=0)
    info["senet50"] = {
        "parameters": int(net.count_params()), "tensors_in_file": len(original),
        "missing": sorted(loaded.keys() - original.keys()), "unexpected": sorted(original.keys() - loaded.keys()),
        "input_shape": list(x.shape), "output_shape": list(embedding.shape),
        "output_range": [float(embedding.min()), float(embedding.max())],
    }
    checks[running[3]] = (
        embedding.shape == (4, 2048) and bool(np.isfinite(embedding).all()) and float(embedding.std()) > 0)

    # Same input through both networks, up to the pooled embedding.
    trained = tf.keras.models.load_model(OLD / "Final_Model/model.h5", compile=False)
    pooled = tf.keras.Model(trained.input, trained.get_layer("avg_pool").output).predict(x, verbose=0).reshape(4, -1)
    old["largest_embedding_difference"] = float(np.abs(pooled - embedding).max())
    checks[running[4]] = old["largest_embedding_difference"] < 1e-4
    return checks, info


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("environment", choices=["main", "keras_ref"])
    name = parser.parse_args().environment
    checks, info = {"main": check_main, "keras_ref": check_keras_ref}[name]()
    section = {"checked_utc": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M"),
               "python": platform.python_version(), "os": f"{platform.system()} {platform.version()}",
               "all_passed": all(checks.values()), "checks": {k: bool(v) for k, v in checks.items()}, **info}
    output = ROOT / "results/env.json"
    report = json.loads(output.read_text("utf-8")) if output.exists() else {}
    report[name] = section
    output.write_text(json.dumps(dict(sorted(report.items(), reverse=True)), indent=2) + "\n", "utf-8", newline="\n")
    for check, passed in checks.items():
        print("PASS" if passed else "FAIL", check)
    return 0 if section["all_passed"] else 1


if __name__ == "__main__":
    sys.exit(main())
