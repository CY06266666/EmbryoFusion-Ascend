"""Ascend 910B device binding and inference precision."""

import random
from contextlib import nullcontext

import numpy as np
import torch
import torch_npu  # noqa: F401  Registers the Ascend backend in PyTorch.


def resolve_device(name="npu:0"):
    """Bind this worker to a single visible NPU before loading the model."""
    prefix, _, suffix = name.partition(":")
    if prefix != "npu" or not suffix.isdecimal():
        raise ValueError("Expected an Ascend device such as npu:0")
    index = int(suffix)
    if not torch.npu.is_available():
        raise RuntimeError("Ascend NPU unavailable. Check the driver and CANN environment.")
    if index >= torch.npu.device_count():
        raise ValueError(f"Device {name} is not visible to this process")
    torch.npu.set_device(index)
    return torch.device(f"npu:{index}")


def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.npu.manual_seed_all(seed)
    torch.use_deterministic_algorithms(True, warn_only=True)


def precision_context(precision):
    if precision == "fp32":
        return nullcontext()
    dtype = {"fp16": torch.float16, "bf16": torch.bfloat16}[precision]
    return torch.npu.amp.autocast(dtype=dtype)
