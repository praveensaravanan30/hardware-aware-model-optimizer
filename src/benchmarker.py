"""Benchmark a model for latency, throughput, and on-disk size."""

from __future__ import annotations

import os
import statistics
import tempfile
import time
from dataclasses import dataclass, field

import torch
import torch.nn as nn


@dataclass
class BenchmarkResult:
    model_name: str
    mode: str
    hardware: str
    latency_ms_median: float
    latency_ms_p95: float
    throughput_fps_b1: float
    throughput_fps_b8: float
    model_size_mb: float
    sparsity_pct: float = 0.0
    extra: dict = field(default_factory=dict)

    def as_row(self) -> dict:
        return {
            "model": self.model_name,
            "mode": self.mode,
            "hardware": self.hardware,
            "latency_ms (median)": round(self.latency_ms_median, 2),
            "latency_ms (p95)": round(self.latency_ms_p95, 2),
            "throughput_fps (b=1)": round(self.throughput_fps_b1, 1),
            "throughput_fps (b=8)": round(self.throughput_fps_b8, 1),
            "size_mb": round(self.model_size_mb, 2),
            "sparsity_%": round(self.sparsity_pct, 1),
        }


def _measure_latency(
    model: nn.Module,
    sample_input: torch.Tensor,
    n_warmup: int = 20,
    n_runs: int = 100,
) -> tuple[float, float]:
    """Return (median_ms, p95_ms) latency for batch=1 inference."""
    model.eval()
    with torch.no_grad():
        for _ in range(n_warmup):
            try:
                model(sample_input)
            except Exception:
                break

        times: list[float] = []
        for _ in range(n_runs):
            t0 = time.perf_counter()
            try:
                model(sample_input)
            except Exception:
                return 0.0, 0.0
            times.append((time.perf_counter() - t0) * 1000)

    if not times:
        return 0.0, 0.0
    times.sort()
    median = statistics.median(times)
    p95 = times[int(0.95 * len(times))]
    return median, p95


def _measure_throughput(
    model: nn.Module,
    sample_input: torch.Tensor,
    batch_size: int,
    duration_s: float = 3.0,
) -> float:
    """Return FPS (images/sec) for a given batch size over *duration_s* seconds."""
    batched = sample_input.repeat(batch_size, 1, 1, 1)
    model.eval()
    count = 0
    t_end = time.perf_counter() + duration_s
    with torch.no_grad():
        while time.perf_counter() < t_end:
            try:
                model(batched)
            except Exception:
                return 0.0
            count += batch_size
    elapsed = duration_s
    return count / elapsed


def _model_size_mb(model: nn.Module) -> float:
    """Save model state_dict to a temp file and return size in MB."""
    try:
        with tempfile.NamedTemporaryFile(suffix=".pt", delete=False) as f:
            path = f.name
        torch.save(model.state_dict(), path)
        size = os.path.getsize(path) / (1024 ** 2)
        os.unlink(path)
        return size
    except Exception:
        return 0.0


def benchmark(
    model: nn.Module,
    model_name: str,
    mode: str,
    hardware: str,
    sample_input: torch.Tensor,
    sparsity_pct: float = 0.0,
) -> BenchmarkResult:
    """Run a full benchmark suite and return a BenchmarkResult."""
    print(f"  Benchmarking {model_name} [{mode}] on {hardware} …", flush=True)

    latency_median, latency_p95 = _measure_latency(model, sample_input)
    fps_b1 = _measure_throughput(model, sample_input, batch_size=1)
    fps_b8 = _measure_throughput(model, sample_input, batch_size=8)
    size_mb = _model_size_mb(model)

    return BenchmarkResult(
        model_name=model_name,
        mode=mode,
        hardware=hardware,
        latency_ms_median=latency_median,
        latency_ms_p95=latency_p95,
        throughput_fps_b1=fps_b1,
        throughput_fps_b8=fps_b8,
        model_size_mb=size_mb,
        sparsity_pct=sparsity_pct,
    )
