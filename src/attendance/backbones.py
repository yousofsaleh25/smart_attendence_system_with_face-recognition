"""The two backbones behind one interface. Only what the plan lists as different between the models is here."""

import json
from dataclasses import dataclass
from functools import partial

import numpy as np
import torch

from attendance.lvface import LATE_BLOCKS, load_lvface
from attendance.photos import ROOT, WORK
from attendance.senet import load_senet50

BGR_MEANS = np.array([91.4953, 103.8827, 131.0912], np.float32)
PRETRAINED = json.loads((ROOT / "configs/pretrained.json").read_text("utf-8"))


def vggface2_input(images):
    """RGB images, 0 to 255, height x width x 3. SENet50 takes BGR, 0 to 255, minus the means."""
    return torch.from_numpy((np.stack(images).astype(np.float32)[..., ::-1] - BGR_MEANS).transpose(0, 3, 1, 2).copy())


def lvface_input(images):
    """LVFace takes RGB scaled to [-1, 1]."""
    return torch.from_numpy((np.stack(images).astype(np.float32) / 127.5 - 1).transpose(0, 3, 1, 2).copy())


@dataclass
class Backbone:
    name: str
    crop: str
    prepare: callable
    load: callable
    size: int
    late_modules: callable  # The part that is trained in fine-tuned mode.

    def build(self, device="cuda"):
        """The pretrained model with everything frozen, in evaluation mode, in 32-bit precision."""
        return self.load().requires_grad_(False).eval().to(device)

    def late_parameters(self, model):
        """The trainable tensors of fine-tuned mode by name: the last blocks, without batch normalisation."""
        frozen = {id(p) for m in model.modules() if isinstance(m, torch.nn.modules.batchnorm._BatchNorm) for p in m.parameters()}
        late = {id(p) for module in self.late_modules(model) for p in module.parameters()} - frozen
        return {name: p for name, p in model.named_parameters() if id(p) in late}


BACKBONES = {
    "senet50": Backbone("senet50", "vggface2_224", vggface2_input,
                        partial(load_senet50, WORK / "weights" / PRETRAINED["senet50"]["file"]), 2048, lambda m: [m.stage5]),
    "lvface_b": Backbone("lvface_b", "lvface_112", lvface_input,
                         partial(load_lvface, WORK / "weights" / PRETRAINED["lvface_b"]["file"], WORK / "repos/LVFace",
                                 PRETRAINED["lvface_b"]), 512, lambda m: list(m.blocks[-LATE_BLOCKS:])),
}
