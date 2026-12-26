"""Settings that make the same seed give the same numbers."""

import os

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")  # Must be set before the GPU is first used.

import torch


def make_repeatable():
    torch.use_deterministic_algorithms(True)  # Raises an error if an operation cannot be repeated exactly.
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
