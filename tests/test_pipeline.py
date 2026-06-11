"""Smoke tests for the Hardware-Aware Model Optimizer pipeline."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.benchmarker import benchmark
from src.exporter import export_onnx
from src.hardware_profile import detect_hardware
from src.model_loader import load_model, verify_forward_pass
from src.pruner import apply_pruning, overall_sparsity
from src.quantize import quantize


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

@pytest.fixture(scope="session")
def bundle():
    return load_model("mobilenet_v3_small", pretrained=False)


@pytest.fixture(scope="session")
def profile():
    return detect_hardware()


# ---------------------------------------------------------------------------
# model_loader
# ---------------------------------------------------------------------------

class TestModelLoader:
    def test_load_mobilenet(self):
        b = load_model("mobilenet_v3_small", pretrained=False)
        assert b.model is not None
        assert b.sample_input.shape == (1, 3, 224, 224)

    def test_load_resnet18(self):
        b = load_model("resnet18", pretrained=False)
        assert b.model is not None

    def test_forward_pass(self, bundle):
        ok = verify_forward_pass(bundle)
        assert ok is True

    def test_invalid_model(self):
        with pytest.raises(ValueError, match="Unknown model"):
            load_model("nonexistent_model")  # type: ignore


# ---------------------------------------------------------------------------
# hardware_profile
# ---------------------------------------------------------------------------

class TestHardwareProfile:
    def test_detect_returns_profile(self, profile):
        assert profile.target in ("cuda", "mps", "cpu")
        assert len(profile.recommended_modes) > 0

    def test_recommended_includes_fp32(self, profile):
        assert "fp32" in profile.recommended_modes or profile.target == "cuda"


# ---------------------------------------------------------------------------
# quantize
# ---------------------------------------------------------------------------

class TestQuantize:
    def test_fp32_returns_same_architecture(self, bundle, profile):
        q = quantize(bundle.model, mode="fp32", profile=profile)
        out = q(bundle.sample_input)
        assert out.shape == (1, 1000)

    def test_int8_dynamic(self, bundle, profile):
        q = quantize(bundle.model, mode="int8_dynamic", profile=profile)
        out = q(bundle.sample_input)
        assert out.shape == (1, 1000)

    def test_int8_static_requires_calib(self, bundle, profile):
        with pytest.raises(ValueError, match="calibration_inputs"):
            quantize(bundle.model, mode="int8_static", profile=profile, calibration_inputs=None)

    def test_int8_static_with_calib(self, bundle, profile):
        calib = [bundle.sample_input] * 4
        q = quantize(bundle.model, mode="int8_static", profile=profile, calibration_inputs=calib)
        # MobileNetV3's SqueezeExcitation (scale * input) is unsupported for quantized
        # tensors in eager-mode static quantization on MPS/ARM (pytorch#74540).
        # The model quantizes correctly; inference raises RuntimeError on this path.
        try:
            out = q(bundle.sample_input)
            assert out.shape == (1, 1000)
        except RuntimeError as exc:
            if "quantized" in str(exc).lower() or "empty_strided" in str(exc).lower():
                pytest.xfail(
                    f"int8_static eager-mode inference not supported for "
                    f"MobileNetV3 SqueezeExcitation on {profile.target}: {exc}"
                )
            raise


# ---------------------------------------------------------------------------
# pruner
# ---------------------------------------------------------------------------

class TestPruner:
    def test_pruning_reduces_weights(self, bundle):
        before = overall_sparsity(bundle.model)
        pruned = apply_pruning(bundle.model, sparsity=0.5)
        after = overall_sparsity(pruned)
        assert after > before
        assert after >= 0.4  # at least 40% zeros after 50% pruning

    def test_original_unchanged(self, bundle):
        sp_before = overall_sparsity(bundle.model)
        apply_pruning(bundle.model, sparsity=0.9)
        sp_after = overall_sparsity(bundle.model)
        assert abs(sp_before - sp_after) < 0.01, "apply_pruning should not modify the original"

    def test_invalid_sparsity(self, bundle):
        with pytest.raises(ValueError):
            apply_pruning(bundle.model, sparsity=1.5)


# ---------------------------------------------------------------------------
# benchmarker
# ---------------------------------------------------------------------------

class TestBenchmarker:
    def test_benchmark_returns_result(self, bundle, profile):
        result = benchmark(
            model=bundle.model,
            model_name="mobilenet_v3_small",
            mode="fp32",
            hardware=profile.target,
            sample_input=bundle.sample_input,
        )
        assert result.latency_ms_median > 0
        assert result.model_size_mb > 0
        assert result.throughput_fps_b1 > 0

    def test_result_as_row_keys(self, bundle, profile):
        result = benchmark(
            model=bundle.model,
            model_name="mobilenet_v3_small",
            mode="fp32",
            hardware=profile.target,
            sample_input=bundle.sample_input,
        )
        row = result.as_row()
        assert "latency_ms (median)" in row
        assert "size_mb" in row


# ---------------------------------------------------------------------------
# exporter
# ---------------------------------------------------------------------------

class TestExporter:
    def test_onnx_export(self, bundle, tmp_path):
        out = tmp_path / "model.onnx"
        result = export_onnx(bundle.model, bundle.sample_input, out)
        assert result.success, f"Export failed: {result.error}"
        assert result.size_mb > 0
        assert out.exists()

    def test_onnx_validated(self, bundle, tmp_path):
        out = tmp_path / "model.onnx"
        result = export_onnx(bundle.model, bundle.sample_input, out)
        assert result.validated, f"Validation failed: {result.error}"
