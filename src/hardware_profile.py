"""Detect available hardware and recommend the best optimization strategy."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal

import torch

HardwareTarget = Literal["cuda", "mps", "cpu"]


@dataclass
class HardwareProfile:
    target: HardwareTarget
    device_name: str
    cuda_compute: str | None
    recommended_modes: list[str]
    notes: list[str] = field(default_factory=list)


# Maps hardware target → ordered list of optimization modes (best first)
_STRATEGY: dict[HardwareTarget, list[str]] = {
    "cuda": ["fp16", "int8_static", "int8_dynamic", "fp32"],
    "mps": ["fp32", "int8_dynamic"],      # MPS does not support int8_static or fp16 quantization via torch.quantization
    "cpu": ["int8_dynamic", "int8_static", "fp32"],
}

_NOTES: dict[HardwareTarget, list[str]] = {
    "cuda": [
        "FP16 gives ~2x speedup with no accuracy loss on Tensor Core GPUs.",
        "INT8 static is best for throughput-critical edge GPU deployments.",
        "Use TensorRT for maximum CUDA performance (requires GPU).",
    ],
    "mps": [
        "Apple Silicon MPS supports FP32 and limited INT8 via torch.quantization.",
        "For full INT8 static, export to CoreML instead.",
    ],
    "cpu": [
        "INT8 dynamic quantization is zero-cost (no calibration) and gives 2-4x speedup.",
        "INT8 static requires a calibration dataset but yields smaller model files.",
        "Use ONNX Runtime for cross-platform CPU inference.",
    ],
}


def detect_hardware() -> HardwareProfile:
    """Detect the best available hardware and return an optimization strategy."""
    if torch.cuda.is_available():
        device_name = torch.cuda.get_device_name(0)
        major, minor = torch.cuda.get_device_capability(0)
        compute = f"{major}.{minor}"
        return HardwareProfile(
            target="cuda",
            device_name=device_name,
            cuda_compute=compute,
            recommended_modes=_STRATEGY["cuda"],
            notes=_NOTES["cuda"],
        )
    elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return HardwareProfile(
            target="mps",
            device_name="Apple Silicon MPS",
            cuda_compute=None,
            recommended_modes=_STRATEGY["mps"],
            notes=_NOTES["mps"],
        )
    else:
        import platform
        cpu_name = platform.processor() or "CPU"
        return HardwareProfile(
            target="cpu",
            device_name=cpu_name,
            cuda_compute=None,
            recommended_modes=_STRATEGY["cpu"],
            notes=_NOTES["cpu"],
        )


def print_profile(profile: HardwareProfile) -> None:
    """Pretty-print hardware profile and recommended strategy."""
    sep = "=" * 60
    print(sep)
    print("  Hardware Profile")
    print(sep)
    print(f"  Target device  : {profile.target.upper()}")
    print(f"  Device name    : {profile.device_name}")
    if profile.cuda_compute:
        print(f"  CUDA compute   : {profile.cuda_compute}")
    print(f"  Recommended    : {' > '.join(profile.recommended_modes)}")
    print()
    print("  Notes:")
    for note in profile.notes:
        print(f"    • {note}")
    print(sep)


def get_torch_device(profile: HardwareProfile) -> torch.device:
    return torch.device(profile.target)
