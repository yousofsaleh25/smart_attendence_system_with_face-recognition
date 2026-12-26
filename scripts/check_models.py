"""Settle precision, memory and gradients of both models before the plan is frozen. Writes results/model_b_choice.json.

Uses random input and public practice photos only, and calculates no accuracy.
"""

import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from attendance.backbones import BACKBONES, PRETRAINED
from attendance.dataset import open_photos
from attendance.lvface import load_lvface
from attendance.photos import ROOT, WORK, run_safely
from attendance.splits import outer_split
from attendance.training import Trainer

LIMIT = 0.9999


def precision(photos):
    """Compare LVFace's original forward pass, with its 16-bit autocast, with ours in 32 bits."""
    backbone, record = BACKBONES["lvface_b"], PRETRAINED["lvface_b"]
    chosen = sorted(photos.detected)[::4][:24]
    noise = torch.from_numpy(np.random.default_rng(0).uniform(-1, 1, (8, 3, 112, 112)).astype(np.float32))
    x = torch.cat([noise, backbone.prepare([photos.crop(p, backbone.crop) for p in chosen])]).cuda()
    kinds = {}
    for full in (False, True):
        model = load_lvface(WORK / "weights" / record["file"], WORK / "repos/LVFace", record, full).cuda()
        seen = set()
        hooks = [m.register_forward_hook(lambda m, i, o: seen.add(str(o.dtype))) for m in model.modules() if isinstance(m, torch.nn.Linear)]
        with torch.no_grad():
            value = torch.cat([model(part) for part in x.split(8)]).double()
        for hook in hooks:
            hook.remove()
        kinds[full] = value, sorted(seen)
        del model
    (ours, ours_types), (theirs, theirs_types) = kinds[True], kinds[False]
    cosine = torch.nn.functional.cosine_similarity(ours, theirs)
    return {"chosen": "32-bit for both models, set in src/attendance/lvface.py; the pinned repository is not edited",
            "types_in_linear_layers": {"original": theirs_types, "ours": ours_types},
            "random_inputs": 8, "face_crops": len(chosen), "limit": LIMIT,
            "lowest_cosine_random": float(cosine[:8].min()), "lowest_cosine_faces": float(cosine[8:].min()),
            "largest_difference": float((ours - theirs).abs().max()), "largest_value": float(theirs.abs().max())}


def one_step(name, photos, config):
    """One real optimiser step in each mode with a full batch, then compare every tensor. Peak memory of that step."""
    trainer = Trainer(BACKBONES[name], photos, config)
    train = outer_split(photos.rows, 1)[0]
    batch = sorted(train)[:: len(train) // 16][:16]
    trainer.plain()
    trainer.first_head = (lambda head: lambda *_: head)(trainer.first_head(train, photos.label))
    result = {"trainable_backbone_parameters": sum(p.numel() for p in trainer.late.values())}
    for mode, settings in config["modes"].items():
        for number, setting in enumerate(settings):
            trainer.reset()
            before, heads = {k: v.cpu().clone() for k, v in trainer.model.state_dict().items()}, {}
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats()
            started = time.time()
            loss = trainer.train(mode, setting, batch, photos.label, 42, [1], lambda e, head: heads.update(end=head.clone()))
            torch.cuda.synchronize()
            peak, reserved = torch.cuda.max_memory_allocated(), torch.cuda.max_memory_reserved()
            changed = {k for k, v in trainer.model.state_dict().items() if not torch.equal(before[k], v.cpu())}
            meant = set(trainer.late) if mode == "fine_tuned" else set()
            result[f"{mode}_{number}"] = {
                "settings": setting, "photos_in_step": len(batch), "loss": loss[0], "seconds": round(time.time() - started, 2),
                "peak_memory_mb": round(peak / 2**20), "peak_reserved_mb": round(reserved / 2**20),
                "head_changed": not torch.equal(heads["end"], trainer.first_head()),
                "tensors_meant_to_train": len(meant), "of_these_changed": len(meant & changed),
                "frozen_tensors": len(before) - len(meant), "of_these_changed_by_mistake": len(changed - meant)}
    result["passed"] = all(r["head_changed"] and r["of_these_changed"] == r["tensors_meant_to_train"] and not r["of_these_changed_by_mistake"]
                           for r in result.values() if isinstance(r, dict))
    return result


def main():
    config = yaml.safe_load((ROOT / "configs/experiment.yaml").read_text("utf-8"))
    photos = open_photos("practice")
    bits = precision(photos)
    steps = {}
    for name in BACKBONES:
        steps[name] = one_step(name, photos, config)
        torch.cuda.empty_cache()
    total = torch.cuda.get_device_properties(0).total_memory
    peak = max(r["peak_reserved_mb"] for s in steps.values() for r in s.values() if isinstance(r, dict))
    fits = config["training"]["micro_batch"] == config["training"]["batch"] and peak * 2**20 < 0.9 * total
    passed = min(bits["lowest_cosine_random"], bits["lowest_cosine_faces"]) >= LIMIT and fits and all(s["passed"] for s in steps.values())
    report = {"model_b": "LVFace-B" if passed else "undecided", "code_commit": PRETRAINED["lvface_b"]["code_commit"], "passed": passed,
              "data": "random input and public practice photos (FEI); no accuracy was calculated",
              "gpu_memory_mb": round(total / 2**20), "batch_fits_without_accumulation": fits, "precision": bits, "one_training_step": steps}
    (ROOT / "results/model_b_choice.json").write_text(json.dumps(report, indent=2) + "\n", "utf-8", newline="\n")
    print(json.dumps(report, indent=1))
    return 0 if passed else 1


if __name__ == "__main__":
    sys.exit(run_safely(main))
