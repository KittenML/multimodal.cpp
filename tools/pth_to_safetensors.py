#!/usr/bin/env python3
"""pth_to_safetensors.py IN.pth OUT.safetensors: a state dict of tensors, unchanged (F32 stays F32)."""
import sys

import torch
from safetensors.torch import save_file

state = torch.load(sys.argv[1], map_location="cpu", weights_only=True)
save_file({name: tensor.contiguous() for name, tensor in state.items()}, sys.argv[2])
