#!/usr/bin/env python3
"""Main CLI entry point for the Hardware-Aware Model Optimizer pipeline.

Usage
-----
    python scripts/run_pipeline.py --help
    python scripts/run_pipeline.py --model mobilenet_v3_small --modes fp32 int8_dynamic int8_static
    python scripts/run_pipeline.py --model resnet50 --modes fp32 fp16 --export-onnx
    python scripts/run_pipeline.py --model mobilenet_v3_small --modes fp32 int8_dynamic --prune 0.3
"""

from __future__ import annotations

import argparse
import csv
import sys
from datetime import date
from pathlib import Path

# Allow running from the project root without installing
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.benchmarker import BenchmarkResult, benchmark
from src.exporter import export_onnx
from src.hardware_profile import detect_hardware, print_profile
from src.model_loader import SUPPORTED_MODELS, load_model, verify_forward_pass
from src.pruner import apply_pruning, overall_sparsity
from src.quantize import QuantMode, quantize


RESULTS_DIR = Path(__file__).resolve().parent.parent / "results"
ALL_MODES: list[QuantMode] = ["fp32", "fp16", "int8_dynamic", "int8_static"]


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Hardware-Aware Model Optimizer — benchmark and export pipeline"
    )
    p.add_argument(
        "--model",
        default="mobilenet_v3_small",
        choices=list(SUPPORTED_MODELS),
        help="Model architecture to benchmark (default: mobilenet_v3_small)",
    )
    p.add_argument(
        "--modes",
        nargs="+",
        default=["fp32", "int8_dynamic"],
        choices=ALL_MODES,
        metavar="MODE",
        help=f"Optimization modes to run. Options: {ALL_MODES}",
    )
    p.add_argument(
        "--export-onnx",
        action="store_true",
        help="Export the fp32 and int8_dynamic models to ONNX after benchmarking",
    )
    p.add_argument(
        "--prune",
        type=float,
        default=0.0,
        metavar="SPARSITY",
        help="Apply magnitude pruning before quantization (e.g. 0.3 = 30%% sparsity)",
    )
    p.add_argument(
        "--no-pretrained",
        action="store_true",
        help="Use randomly initialized weights instead of pretrained",
    )
    p.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Path for the output CSV (default: results/benchmark_YYYY-MM-DD.csv)",
    )
    return p.parse_args()


def run(args: argparse.Namespace) -> list[BenchmarkResult]:
    # --- Hardware ---
    profile = detect_hardware()
    print_profile(profile)

    # --- Load model ---
    print(f"\nLoading {args.model} (pretrained={not args.no_pretrained}) …")
    bundle = load_model(args.model, pretrained=not args.no_pretrained)
    verify_forward_pass(bundle)
    print(f"  Forward pass OK  —  input: {tuple(bundle.sample_input.shape)}")

    # --- Optional pruning ---
    base_model = bundle.model
    prune_label = ""
    if args.prune > 0:
        print(f"\nApplying magnitude pruning (sparsity={args.prune:.0%}) …")
        base_model = apply_pruning(base_model, sparsity=args.prune)
        actual = overall_sparsity(base_model)
        print(f"  Actual sparsity: {actual:.1%}")
        prune_label = f"+prune{int(args.prune*100)}"

    # Build calibration inputs for int8_static (reuse sample input × 32)
    calib_inputs = [bundle.sample_input] * 32

    results: list[BenchmarkResult] = []
    onnx_dir = RESULTS_DIR / "onnx"

    print(f"\nRunning {len(args.modes)} mode(s): {args.modes}\n")

    for mode in args.modes:
        mode_full = f"{mode}{prune_label}"
        try:
            q_model = quantize(
                base_model,
                mode=mode,
                profile=profile,
                calibration_inputs=(calib_inputs if mode == "int8_static" else None),
            )
        except Exception as exc:
            print(f"  [SKIP] {mode}: quantization failed — {exc}")
            continue

        sparsity_pct = overall_sparsity(q_model) * 100 if args.prune > 0 else 0.0

        try:
            result = benchmark(
                model=q_model,
                model_name=args.model,
                mode=mode_full,
                hardware=profile.target,
                sample_input=bundle.sample_input,
                sparsity_pct=sparsity_pct,
            )
        except RuntimeError as exc:
            print(f"  [SKIP] {mode}: inference failed — {exc}")
            continue
        results.append(result)

        if args.export_onnx and mode in ("fp32", "int8_dynamic"):
            onnx_path = onnx_dir / f"{args.model}_{mode_full}.onnx"
            print(f"  Exporting ONNX → {onnx_path.name} …")
            export_result = export_onnx(q_model, bundle.sample_input, onnx_path)
            if export_result.success:
                status = "validated ✓" if export_result.validated else "exported (validation failed)"
                print(f"    {status}  |  {export_result.size_mb:.2f} MB")
            else:
                print(f"    Export failed: {export_result.error}")

    return results


def save_csv(results: list[BenchmarkResult], output: Path) -> None:
    output.parent.mkdir(parents=True, exist_ok=True)
    rows = [r.as_row() for r in results]
    if not rows:
        return
    with open(output, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    print(f"\nResults saved → {output}")


def print_table(results: list[BenchmarkResult]) -> None:
    try:
        from tabulate import tabulate
        rows = [r.as_row() for r in results]
        print("\n" + tabulate(rows, headers="keys", tablefmt="github"))
    except ImportError:
        print("\n--- Results ---")
        for r in results:
            print(r.as_row())


def main() -> None:
    args = parse_args()
    results = run(args)

    if not results:
        print("\nNo results collected.")
        return

    print_table(results)

    csv_path = args.output or (
        RESULTS_DIR / f"benchmark_{args.model}_{date.today()}.csv"
    )
    save_csv(results, csv_path)


if __name__ == "__main__":
    main()
