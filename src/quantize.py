"""Apply hardware-aware quantization to a PyTorch model.

Supported modes
---------------
fp32         — no change, baseline
fp16         — half-precision (CUDA only; silently falls back to fp32 on CPU/MPS)
int8_dynamic — torch.quantization.quantize_dynamic (CPU, no calibration needed)
int8_static  — torch.quantization.prepare + calibrate + convert (CPU)
"""

from __future__ import annotations

import copy
import platform
from typing import Literal

import torch
import torch.nn as nn
import torch.quantization as tq

from src.hardware_profile import HardwareProfile

QuantMode = Literal["fp32", "fp16", "int8_dynamic", "int8_static"]

# Layer types targeted by dynamic and static INT8 quantization
_DYNAMIC_TARGETS = {nn.Linear, nn.Conv2d}


def _select_qengine() -> str:
    """Pick the right quantization backend for this machine.

    - Apple Silicon / ARM → qnnpack
    - x86-64             → fbgemm (Intel/AMD)
    """
    machine = platform.machine().lower()
    if machine in ("arm64", "aarch64"):
        return "qnnpack"
    return "fbgemm"


def quantize(
    model: nn.Module,
    mode: QuantMode,
    profile: HardwareProfile,
    calibration_inputs: list[torch.Tensor] | None = None,
) -> nn.Module:
    """Return an optimized copy of *model* without modifying the original.

    Args:
        model: Model in eval mode.
        mode: Quantization strategy to apply.
        profile: Hardware profile from detect_hardware().
        calibration_inputs: Required for int8_static; list of sample tensors
            used to collect activation statistics.

    Returns:
        New quantized / cast model in eval mode.
    """
    model = copy.deepcopy(model)
    model.eval()

    if mode == "fp32":
        return model

    if mode == "fp16":
        if profile.target == "cuda":
            return model.half().cuda()
        # FP16 inference is not stable on CPU/MPS via .half() — fall back gracefully
        print(
            "[quantize] fp16 requested but target is not CUDA — "
            "returning fp32 model."
        )
        return model

    if mode == "int8_dynamic":
        engine = _select_qengine()
        torch.backends.quantized.engine = engine
        return tq.quantize_dynamic(
            model,
            _DYNAMIC_TARGETS,
            dtype=torch.qint8,
        )

    if mode == "int8_static":
        if calibration_inputs is None:
            raise ValueError(
                "int8_static requires calibration_inputs "
                "(a list of sample input tensors)."
            )
        engine = _select_qengine()
        torch.backends.quantized.engine = engine
        # QuantWrapper adds QuantStub/DeQuantStub so the model accepts float input
        wrapped = tq.QuantWrapper(model)
        wrapped.qconfig = tq.get_default_qconfig(engine)
        tq.prepare(wrapped, inplace=True)
        with torch.no_grad():
            for inp in calibration_inputs:
                wrapped(inp)
        tq.convert(wrapped, inplace=True)
        return wrapped

    raise ValueError(f"Unknown quantization mode: {mode!r}")


def mode_label(mode: QuantMode) -> str:
    labels = {
        "fp32": "FP32 (baseline)",
        "fp16": "FP16 (half-precision)",
        "int8_dynamic": "INT8 Dynamic",
        "int8_static": "INT8 Static",
    }
    return labels.get(mode, mode)
