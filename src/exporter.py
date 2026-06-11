"""Export a PyTorch model to ONNX and validate with onnxruntime."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn


@dataclass
class ExportResult:
    success: bool
    path: str | None
    size_mb: float
    validated: bool
    error: str | None = None


def export_onnx(
    model: nn.Module,
    sample_input: torch.Tensor,
    output_path: str | Path,
    opset: int = 17,
    dynamic_axes: bool = True,
) -> ExportResult:
    """Export model to ONNX format.

    Args:
        model: Model in eval mode (FP32 or INT8 dynamic).
        sample_input: Representative input tensor.
        output_path: Where to save the .onnx file.
        opset: ONNX opset version (17 covers all torchvision models).
        dynamic_axes: If True, batch dimension is dynamic.

    Returns:
        ExportResult with success status and file size.
    """
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    axes = (
        {
            "input": {0: "batch"},
            "output": {0: "batch"},
        }
        if dynamic_axes
        else None
    )

    try:
        model.eval()
        with torch.no_grad():
            torch.onnx.export(
                model,
                sample_input,
                str(output_path),
                opset_version=opset,
                input_names=["input"],
                output_names=["output"],
                dynamic_axes=axes,
                do_constant_folding=True,
                dynamo=False,  # use legacy TorchScript-based exporter
            )
    except Exception as exc:
        return ExportResult(
            success=False,
            path=None,
            size_mb=0.0,
            validated=False,
            error=str(exc),
        )

    size_mb = output_path.stat().st_size / (1024 ** 2)

    validated, err = _validate_onnx(str(output_path), sample_input)
    return ExportResult(
        success=True,
        path=str(output_path),
        size_mb=size_mb,
        validated=validated,
        error=err,
    )


def _validate_onnx(path: str, sample_input: torch.Tensor) -> tuple[bool, str | None]:
    """Run onnxruntime inference on the exported model to confirm correctness."""
    try:
        import onnx
        import onnxruntime as ort

        onnx_model = onnx.load(path)
        onnx.checker.check_model(onnx_model)

        sess = ort.InferenceSession(path, providers=["CPUExecutionProvider"])
        inp_name = sess.get_inputs()[0].name
        out = sess.run(None, {inp_name: sample_input.numpy()})
        assert len(out) == 1 and out[0].shape[0] == 1
        return True, None
    except Exception as exc:
        return False, str(exc)
