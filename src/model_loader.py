"""Load pretrained torchvision models and produce sample input tensors."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import torch
import torch.nn as nn
import torchvision.models as tvm

ModelName = Literal["mobilenet_v3_small", "mobilenet_v3_large", "resnet50", "resnet18"]

SUPPORTED_MODELS: dict[str, tuple[callable, dict]] = {
    "mobilenet_v3_small": (
        tvm.mobilenet_v3_small,
        {"weights": tvm.MobileNet_V3_Small_Weights.IMAGENET1K_V1},
    ),
    "mobilenet_v3_large": (
        tvm.mobilenet_v3_large,
        {"weights": tvm.MobileNet_V3_Large_Weights.IMAGENET1K_V2},
    ),
    "resnet50": (
        tvm.resnet50,
        {"weights": tvm.ResNet50_Weights.IMAGENET1K_V2},
    ),
    "resnet18": (
        tvm.resnet18,
        {"weights": tvm.ResNet18_Weights.IMAGENET1K_V1},
    ),
}


@dataclass
class ModelBundle:
    name: str
    model: nn.Module
    sample_input: torch.Tensor
    num_classes: int = 1000
    input_size: tuple[int, int] = (224, 224)


def load_model(name: ModelName, pretrained: bool = True) -> ModelBundle:
    """Load a pretrained model by name and return a ModelBundle.

    Args:
        name: One of the supported model names.
        pretrained: Whether to load ImageNet-pretrained weights.

    Returns:
        ModelBundle with model in eval mode and a (1, 3, 224, 224) sample input.
    """
    if name not in SUPPORTED_MODELS:
        raise ValueError(
            f"Unknown model '{name}'. Supported: {list(SUPPORTED_MODELS)}"
        )

    factory, kwargs = SUPPORTED_MODELS[name]
    if not pretrained:
        kwargs = {k: None for k in kwargs}

    model: nn.Module = factory(**kwargs)
    model.eval()

    sample_input = torch.randn(1, 3, 224, 224)

    return ModelBundle(
        name=name,
        model=model,
        sample_input=sample_input,
    )


def verify_forward_pass(bundle: ModelBundle) -> bool:
    """Run a single forward pass to confirm the model loads correctly."""
    with torch.no_grad():
        out = bundle.model(bundle.sample_input)
    assert out.shape == (1, bundle.num_classes), (
        f"Expected output shape (1, {bundle.num_classes}), got {out.shape}"
    )
    return True
