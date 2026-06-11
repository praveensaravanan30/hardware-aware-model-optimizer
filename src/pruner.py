"""Magnitude-based unstructured pruning for Conv2d and Linear layers."""

from __future__ import annotations

import copy

import torch
import torch.nn as nn
import torch.nn.utils.prune as prune


def apply_pruning(
    model: nn.Module,
    sparsity: float = 0.3,
    layer_types: tuple[type, ...] = (nn.Conv2d, nn.Linear),
) -> nn.Module:
    """Apply L1 unstructured pruning to all matching layers.

    Args:
        model: Model to prune (will be deep-copied; original untouched).
        sparsity: Fraction of weights to zero out, e.g. 0.3 = 30%.
        layer_types: Which layer types to prune.

    Returns:
        Pruned model with pruning masks applied permanently.
    """
    if not 0.0 <= sparsity < 1.0:
        raise ValueError(f"sparsity must be in [0, 1), got {sparsity}")

    model = copy.deepcopy(model)
    model.eval()

    for module in model.modules():
        if isinstance(module, layer_types):
            prune.l1_unstructured(module, name="weight", amount=sparsity)
            prune.remove(module, "weight")  # make mask permanent

    return model


def sparsity_report(model: nn.Module) -> dict[str, float]:
    """Return per-layer sparsity (fraction of zero weights) for named layers."""
    report: dict[str, float] = {}
    for name, module in model.named_modules():
        if isinstance(module, (nn.Conv2d, nn.Linear)):
            weight = module.weight
            zeros = float((weight == 0).sum())
            total = float(weight.numel())
            report[name] = zeros / total if total > 0 else 0.0
    return report


def overall_sparsity(model: nn.Module) -> float:
    """Return the overall fraction of zero weights across all Conv2d + Linear layers."""
    total_zeros = 0
    total_params = 0
    for module in model.modules():
        if isinstance(module, (nn.Conv2d, nn.Linear)):
            total_zeros += int((module.weight == 0).sum())
            total_params += module.weight.numel()
    return total_zeros / total_params if total_params > 0 else 0.0
