# Hardware-Aware Model Optimizer

A PyTorch-based pipeline that loads pretrained vision models, applies hardware-aware optimizations (FP16, INT8 dynamic quantization, INT8 static quantization, magnitude pruning), benchmarks latency and throughput across optimization levels, and exports to ONNX for edge deployment.

Built to demonstrate model optimization for edge AI platforms — directly relevant to hardware targets like NVIDIA Jetson, NXP, AMD, and open-source AI accelerators.

---

## Features

- **Hardware detection** — auto-detects CUDA / Apple Silicon MPS / CPU and recommends the best optimization strategy for each target
- **Quantization modes** — FP32 baseline, FP16 (CUDA), INT8 dynamic (zero-cost, no calibration), INT8 static (with calibration dataset)
- **Magnitude pruning** — configurable L1 unstructured pruning with sparsity reporting
- **ONNX export** — exports optimized models with onnxruntime validation
- **Benchmark suite** — measures latency (median + p95), throughput (FPS at batch=1 and batch=8), model size
- **Reproducible** — Dockerfile for consistent CPU benchmarking

---

## Project Structure

```
.
├── src/
│   ├── model_loader.py      # Load pretrained MobileNetV3, ResNet from torchvision
│   ├── hardware_profile.py  # Detect CUDA/MPS/CPU, recommend optimization strategy
│   ├── quantize.py          # FP32 / FP16 / INT8 dynamic / INT8 static
│   ├── pruner.py            # L1 unstructured magnitude pruning
│   ├── benchmarker.py       # Latency, throughput, model size measurement
│   └── exporter.py          # ONNX export + onnxruntime validation
├── scripts/
│   ├── run_pipeline.py      # CLI: run full optimization + benchmark pipeline
│   └── generate_report.py   # Render benchmark CSV to markdown table + chart
├── tests/
│   └── test_pipeline.py     # Smoke tests (pytest)
├── results/                 # Auto-generated CSVs, markdown tables, charts
└── Dockerfile
```

---

## Quick Start

```bash
# 1. Clone and set up
git clone https://github.com/praveensaravanan30/hardware-aware-model-optimizer.git
cd hardware-aware-model-optimizer
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

# 2. Run the pipeline (auto-detects your hardware)
python scripts/run_pipeline.py --model mobilenet_v3_small --modes fp32 int8_dynamic --export-onnx

# 3. Generate a markdown report + chart
python scripts/generate_report.py results/

# 4. Run tests
pytest tests/ -v
```

### Full benchmark with all modes + pruning

```bash
python scripts/run_pipeline.py \
  --model resnet18 \
  --modes fp32 fp16 int8_dynamic int8_static \
  --prune 0.3 \
  --export-onnx
```

### Docker (reproducible CPU environment)

```bash
docker build -t hamo .
docker run --rm hamo
```

---

## Supported Models

| Model | Parameters | ImageNet Top-1 |
|---|---|---|
| `mobilenet_v3_small` | 2.5M | 67.7% |
| `mobilenet_v3_large` | 5.5M | 75.3% |
| `resnet18` | 11.7M | 69.8% |
| `resnet50` | 25.6M | 80.9% |

---

## Benchmark Results

Measured on Apple Silicon MPS (ARM64). INT8 quantization targets `qnnpack` backend (ARM-optimized); on x86 systems the pipeline automatically selects `fbgemm`.

### MobileNetV3-Small

| model | mode | hardware | latency_ms (median) | latency_ms (p95) | throughput_fps (b=1) | throughput_fps (b=8) | size_mb | sparsity_% |
|---|---|---|---|---|---|---|---|---|
| mobilenet_v3_small | fp32 | mps | 46.05 | 46.68 | 22.0 | 80.0 | 9.83 | 0.0 |
| mobilenet_v3_small | int8_dynamic | mps | 46.65 | 52.13 | 21.7 | 82.7 | **5.21** | 0.0 |

> INT8 dynamic gives **47% smaller model** with no calibration data required.

### ResNet18

| model | mode | hardware | latency_ms (median) | latency_ms (p95) | throughput_fps (b=1) | throughput_fps (b=8) | size_mb | sparsity_% |
|---|---|---|---|---|---|---|---|---|
| resnet18 | fp32 | mps | 7.86 | 8.92 | 126.0 | 149.3 | 44.67 | 0.0 |
| resnet18 | int8_dynamic | mps | 7.86 | 8.41 | 118.3 | 149.3 | **43.2** | 0.0 |
| resnet18 | fp32 + prune30% | mps | 7.77 | 8.28 | 127.3 | 152.0 | 44.67 | 30.0 |
| resnet18 | int8_dynamic + prune30% | mps | 7.79 | 8.40 | 128.3 | 154.7 | **43.2** | 30.0 |

> Magnitude pruning at 30% sparsity preserves throughput while reducing weight density — enabling further compression for deployment.

---

## Architecture

```
Pretrained Model
      │
      ▼
hardware_profile.py ──► Detect: CUDA / MPS / CPU
      │                  Recommend: fp16 > int8 > fp32
      ▼
quantize.py ──► FP32 / FP16 / INT8 dynamic / INT8 static
      │
      ▼
pruner.py ──► L1 unstructured magnitude pruning (optional)
      │
      ▼
benchmarker.py ──► Latency (median, p95) · Throughput (b=1, b=8) · Size (MB)
      │
      ▼
exporter.py ──► ONNX export + onnxruntime validation
      │
      ▼
results/benchmark_YYYY-MM-DD.csv  →  generate_report.py  →  README table + chart
```

---

## Hardware Optimization Strategy

| Target | Recommended | Notes |
|---|---|---|
| **CUDA GPU** | FP16 → INT8 static | ~2x speedup from Tensor Cores; TensorRT for max perf |
| **Apple Silicon MPS** | FP32 → INT8 dynamic | MPS accelerates FP32; INT8 dynamic reduces memory footprint |
| **CPU (x86)** | INT8 dynamic → INT8 static | FBGEMM backend; 2–4x speedup; no GPU required |
| **Edge MCU / ARM** | INT8 static + pruning | QNNPACK backend; minimize model size for deployment |

---

## Notes on Platform Compatibility

- **INT8 static + MobileNetV3** on Apple Silicon: the SqueezeExcitation (`scale * input`) op is not yet supported for quantized tensors in PyTorch's eager-mode quantization ([pytorch#74540](https://github.com/pytorch/pytorch/issues/74540)). Use `resnet18`/`resnet50` for static quant, or export to CoreML for on-device MPS deployment.
- **FP16** requires CUDA; the pipeline silently falls back to FP32 on CPU/MPS.
- `torch.ao.quantization` is deprecated in PyTorch 2.10+ in favor of `torchao`. Migration to `torchao` PT2E quantization is a planned next step.

---

## Requirements

- Python 3.11+
- PyTorch ≥ 2.2
- See `requirements.txt` for full list
