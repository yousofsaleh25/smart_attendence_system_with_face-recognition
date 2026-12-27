"""The three pretrained models behind the interface of attendance/backbones.py. Nothing is trained here.

Model C lives in this package, because every file in src/attendance is part of the fingerprint of the student runs.
"""

import hashlib
import importlib.util
import json
import sys
import types

import numpy as np
import torch
from torch.nn import functional as F

from attendance.backbones import BACKBONES, Backbone, lvface_input
from attendance.photos import ROOT, WORK
from attendance.repeatable import make_repeatable

ADAFACE = json.loads((ROOT / "configs/adaface.json").read_text("utf-8"))
ADAFACE_CODE = WORK / "repos/adaface_ir101_webface12m"
LATE_BLOCKS = 3  # Only where the model is cut into two parts. Neither part is trained.


def load_adaface():
    """AdaFace IR-101 trained on WebFace12M, from the author's release, with the author's own model file."""
    code = ADAFACE_CODE / ADAFACE["code_file"]
    if hashlib.sha256(code.read_bytes()).hexdigest() != ADAFACE["code_file_sha256"]:
        raise ValueError("the AdaFace model file is not the pinned one")
    weights = WORK / "weights" / ADAFACE["file"]
    if hashlib.sha256(weights.read_bytes()).hexdigest() != ADAFACE["sha256"]:
        raise ValueError("the AdaFace weights are not the pinned ones")
    # The file imports a counter of operations that only its own demo uses. An empty stand-in avoids installing it.
    for name in ("fvcore", "fvcore.nn"):
        if name not in sys.modules:
            sys.modules[name] = types.ModuleType(name)
    sys.modules["fvcore.nn"].flop_count = None
    spec = importlib.util.spec_from_file_location("adaface_iresnet", code)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    model = module.IR_101((112, 112))
    state = torch.load(weights, map_location="cpu", weights_only=True)
    model.load_state_dict({k.removeprefix("net."): v for k, v in state.items()}, strict=True)
    late = torch.nn.Sequential(*model.body[-LATE_BLOCKS:], model.output_layer)
    model.early = lambda x: model.body[:-LATE_BLOCKS](model.input_layer(x))
    model.late = late.forward
    return model.eval()


# The release says that its input is RGB, scaled to [-1, 1]. The older release on Google Drive takes BGR.
MODELS = {"A": BACKBONES["senet50"], "B": BACKBONES["lvface_b"],
          "C": Backbone("adaface_r100", "lvface_112", lvface_input, load_adaface, 512, lambda m: list(m.body[-LATE_BLOCKS:]))}


class Embedder:
    """Turns face crops into embeddings of length 1, in evaluation mode and 32-bit precision."""

    def __init__(self, letter, batch=16, device="cuda"):
        make_repeatable()
        self.backbone, self.batch, self.device = MODELS[letter], batch, device
        self.model = self.backbone.build(device)

    def __call__(self, crops):
        """`crops` may be any iterable, so that images need not all fit in memory."""
        parts, waiting = [], []

        def flush():
            with torch.no_grad():
                values = self.model.late(self.model.early(self.backbone.prepare(waiting).to(self.device)))
            parts.append(F.normalize(values.double()).cpu().numpy())
            waiting.clear()

        for crop in crops:
            waiting.append(crop)
            if len(waiting) == self.batch:
                flush()
        if waiting:
            flush()
        return np.concatenate(parts) if parts else np.zeros((0, self.backbone.size))
