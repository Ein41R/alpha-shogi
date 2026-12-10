"""Shared runtime defaults for PyTorch."""

from contextlib import nullcontext

import torch

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
# Keep the policy in float32; mixed precision can be added after profiling.
dtype = torch.float32
ctx = nullcontext()
