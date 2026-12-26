"""LVFace-B from the pinned repository, run in 32-bit precision and split into a frozen and a trainable part.

LVFace's own forward pass switches on 16-bit autocast inside its layers. For training without loss scaling
that can lose small gradients, and SENet50 has nothing similar. The two forward methods below repeat LVFace's
computation (backbones/vit.py, MIT licence) without autocast. The pinned files are not edited.
"""

import subprocess
import sys
import types

import torch

LATE_BLOCKS = 5


def attention_32bit(self, x):
    batch, tokens, width = x.shape
    q, k, v = self.qkv(x).reshape(batch, tokens, 3, self.num_heads, width // self.num_heads).permute(2, 0, 3, 1, 4)
    weights = self.attn_drop(((q @ k.transpose(-2, -1)) * self.scale).softmax(dim=-1))
    return self.proj_drop(self.proj((weights @ v).transpose(1, 2).reshape(batch, tokens, width)))


def block_32bit(self, x):
    x = x + self.drop_path(self.attn(self.norm1(x)))
    return x + self.drop_path(self.mlp(self.norm2(x)))


def early(self, x):
    """Patch embedding and all blocks except the last five, which stay frozen in every mode."""
    x = self.pos_drop(self.patch_embed(x) + self.pos_embed)
    for block in self.blocks[:-LATE_BLOCKS]:
        x = block(x)
    return x


def late(self, x):
    for block in self.blocks[-LATE_BLOCKS:]:
        x = block(x)
    return self.feature(self.norm(x).flatten(1))


def load_lvface(path, repository, record, full_precision=True):
    """Load the model. With full_precision=False it is LVFace's original, for comparison."""
    head = subprocess.run(["git", "-C", str(repository), "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
    if head != record["code_commit"]:
        raise ValueError("the LVFace repository is not at the pinned commit")
    if str(repository) not in sys.path:
        sys.path.append(str(repository))
    from backbones import get_model

    model = get_model(record["architecture"], fp16=False)
    model.load_state_dict(torch.load(path, map_location="cpu", weights_only=True), strict=True)
    model.early, model.late = types.MethodType(early, model), types.MethodType(late, model)
    if full_precision:
        for block in model.blocks:
            block.forward = types.MethodType(block_32bit, block)
            block.attn.forward = types.MethodType(attention_32bit, block.attn)
        model.forward = types.MethodType(lambda self, x: self.late(self.early(x)), model)
    return model.eval()
