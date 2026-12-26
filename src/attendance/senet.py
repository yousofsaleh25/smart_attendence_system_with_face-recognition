"""VGGFace2 SENet50 in PyTorch, with the weights of the original Keras release.

Written from the layer definitions in keras-vggface (MIT licence, see docs/licences.md). Details that differ
from common PyTorch ResNets: the stride is in the first 1x1 convolution of a block, padding of the first layer is
asymmetric (2 before, 3 after), the first pooling has no padding, and batch normalisation uses epsilon 1e-4.
"""

import h5py
import torch
from torch import nn
from torch.nn import functional as F

STAGES = {2: (3, 64), 3: (4, 128), 4: (6, 256), 5: (3, 512)}  # stage: (blocks, width)


def batch_norm(channels):
    return nn.BatchNorm2d(channels, eps=1e-4)


class Block(nn.Module):
    def __init__(self, inputs, width, stride, project):
        super().__init__()
        outputs = 4 * width
        self.reduce, self.reduce_bn = nn.Conv2d(inputs, width, 1, stride, bias=False), batch_norm(width)
        self.conv, self.conv_bn = nn.Conv2d(width, width, 3, padding=1, bias=False), batch_norm(width)
        self.increase, self.increase_bn = nn.Conv2d(width, outputs, 1, bias=False), batch_norm(outputs)
        self.down, self.up = nn.Conv2d(outputs, outputs // 16, 1), nn.Conv2d(outputs // 16, outputs, 1)
        self.proj = nn.Conv2d(inputs, outputs, 1, stride, bias=False) if project else None
        self.proj_bn = batch_norm(outputs) if project else None

    def forward(self, x):
        y = F.relu(self.reduce_bn(self.reduce(x)))
        y = F.relu(self.conv_bn(self.conv(y)))
        y = self.increase_bn(self.increase(y))
        # mean() instead of adaptive pooling, whose gradient is not repeatable on the GPU.
        y = y * torch.sigmoid(self.up(F.relu(self.down(y.mean((2, 3), keepdim=True)))))
        return F.relu(y + (x if self.proj is None else self.proj_bn(self.proj(x))))


class SENet50(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv1, self.conv1_bn = nn.Conv2d(3, 64, 7, 2, bias=False), batch_norm(64)
        inputs = 64
        for stage, (blocks, width) in STAGES.items():
            layers = []
            for number in range(blocks):
                first = number == 0
                layers.append(Block(inputs, width, 2 if first and stage > 2 else 1, first))
                inputs = 4 * width
            setattr(self, f"stage{stage}", nn.Sequential(*layers))

    def stem(self, x):
        x = F.relu(self.conv1_bn(self.conv1(F.pad(x, (2, 3, 2, 3)))))
        return F.max_pool2d(x, 3, 2)

    def early(self, x):
        """Everything before the last stage, which stays frozen in every mode."""
        return self.stage4(self.stage3(self.stage2(self.stem(x))))

    def late(self, x):
        return self.stage5(x).mean((2, 3))

    def forward(self, x):
        return self.late(self.early(x))


def keras_tensors(path):
    """Read {(layer, weight): array}. Weight names in the file end in, for example, kernel:0."""
    text = lambda value: value.decode() if isinstance(value, bytes) else value
    with h5py.File(path, "r") as stream:
        group = stream["model_weights"] if "model_weights" in stream else stream
        return {(text(layer), text(name).rsplit("/", 1)[1].split(":")[0]): group[layer][name][()]
                for layer in group.attrs["layer_names"] for name in group[layer].attrs["weight_names"]}


def convert(tensors):
    """Turn the Keras tensors into a PyTorch state dict. Fails if any tensor is left over."""
    layers = {"conv1": "conv1/7x7_s2"}
    for stage, (blocks, _) in STAGES.items():
        for n in range(blocks):
            ours, theirs = f"stage{stage}.{n}", f"conv{stage}_{n + 1}"
            layers |= {f"{ours}.reduce": f"{theirs}_1x1_reduce", f"{ours}.conv": f"{theirs}_3x3",
                       f"{ours}.increase": f"{theirs}_1x1_increase", f"{ours}.down": f"{theirs}_1x1_down",
                       f"{ours}.up": f"{theirs}_1x1_up"}
            if n == 0:
                layers[f"{ours}.proj"] = f"{theirs}_1x1_proj"
    left, state = dict(tensors), {}
    for ours, theirs in layers.items():
        # Keras stores kernels as height, width, input, output; PyTorch as output, input, height, width.
        state[f"{ours}.weight"] = torch.from_numpy(left.pop((theirs, "kernel"))).permute(3, 2, 0, 1).contiguous()
        if (theirs, "bias") in left:
            state[f"{ours}.bias"] = torch.from_numpy(left.pop((theirs, "bias")))
        else:
            for new, old in (("weight", "gamma"), ("bias", "beta"), ("running_mean", "moving_mean"),
                             ("running_var", "moving_variance")):
                state[f"{ours}_bn.{new}"] = torch.from_numpy(left.pop((f"{theirs}/bn", old)))
    if left:
        raise ValueError(f"{len(left)} tensors in the weights file have no place in the model")
    return state


def load_senet50(path):
    model = SENet50()
    keys = model.load_state_dict(convert(keras_tensors(path)), strict=False)
    missing = [k for k in keys.missing_keys if not k.endswith("num_batches_tracked")]
    if missing or keys.unexpected_keys:
        raise ValueError("the SENet50 weights do not fit the model")
    return model.eval()
