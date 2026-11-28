
"""
Standalone SSDLite inference and benchmarking check.

Run from the project root:
python -m phase2_checks.check_ssdlite
"""

import argparse
import json
import statistics
from datetime import datetime
from pathlib import Path

from vision.detection.ssdlite_adapter import (
    SSDLiteDetector,
)


def parse_args():

    parser = argparse.ArgumentParser(
        description="Test pretrained SSDLite detection"
    )

    parser.add_argument(
        "--image",
        required=True,
        help="Path to an input image",
    )

    parser.add_argument(
        "--device",
        choices=["auto", "cpu", "cuda"],
        default="auto",
    )

    parser.add_argument(
        "--threshold",
        type=float,
        default=0.50,
    )

    parser.add_argument(
        "--runs",
        type=int,
        default=10,
    )

    parser.add_argument(
        "--output-dir",
        default="outputs/detection",
    )

    return parser.parse_args()


def main():

    args = parse_args()

    if args.runs < 1:
        raise ValueError(
            "Number of runs must be positive."
        )

    image_path = Path(args.image).resolve()

    if not image_path.is_file():
        raise FileNotFoundError(image_path)

    print("=" * 65)
    print("PHASE II - SSDLITE OBJECT DETECTION")
    print("=" * 65)

    print("Input image:", image_path)
    print("Requested device:", args.device)
    print("Confidence threshold:", args.threshold)
    print("Benchmark runs:", args.runs)

    # Load pretrained detector.
    detector = SSDLiteDetector(
        device=args.device
    )

    print("\nModel loaded successfully.")
    print("Actual device:", detector.device)

    print(
        "Model load time:",
        round(detector.model_load_seconds, 4),
        "seconds",
    )

    # Prepare the GPU/CPU for stable measurements.
    print("\nPerforming 3 warmup iterations...")

    detector.warmup(iterations=3)

    print("Warmup complete.")

    inference_times = []
    total_times = []

    allocated_memory = []
    reserved_memory = []

    result = None
    annotated = None

    print("\nStarting benchmark...")

    for run in range(args.runs):

        result, annotated = detector.detect(
            source=image_path,
            threshold=args.threshold,
        )

        inference_times.append(
            result["inference_ms"]
        )

        total_times.append(
            result["total_seconds"] * 1000
        )

        allocated = result["peak_gpu_allocated_mib"]
        reserved = result["peak_gpu_reserved_mib"]

        if allocated is not None:
            allocated_memory.append(allocated)

        if reserved is not None:
            reserved_memory.append(reserved)

        print(
            f"Run {run + 1:02d}/{args.runs:02d}"
            f" | {result['inference_ms']:.3f} ms"
            f" | Objects: {result['total_objects']}"
        )

    mean_ms = statistics.mean(inference_times)
    mean_total_ms = statistics.mean(total_times)

    benchmark = {
        "runs": args.runs,
        "warmup_runs": 3,

        "mean_inference_ms": round(
            mean_ms, 3
        ),

        "median_inference_ms": round(
            statistics.median(inference_times), 3
        ),

        "min_inference_ms": round(
            min(inference_times), 3
        ),

        "max_inference_ms": round(
            max(inference_times), 3
        ),

        "mean_inference_fps": round(
            1000 / mean_ms, 3
        ) if mean_ms > 0 else None,

        "mean_total_ms": round(
            mean_total_ms, 3
        ),

        "mean_total_fps": round(
            1000 / mean_total_ms, 3
        ) if mean_total_ms > 0 else None,

        "peak_gpu_allocated_mib": (
            max(allocated_memory)
            if allocated_memory
            else None
        ),

        "peak_gpu_reserved_mib": (
            max(reserved_memory)
            if reserved_memory
            else None
        ),
    }

    # Create a separate folder for every experiment.
    run_id = datetime.now().strftime(
        "%Y%m%d_%H%M%S_%f"
    )

    output_dir = (
        Path(args.output_dir)
        / f"ssdlite_{run_id}"
    )

    output_dir.mkdir(
        parents=True,
        exist_ok=False,
    )

    annotated_path = (
        output_dir / "annotated.png"
    )

    json_path = (
        output_dir / "result.json"
    )

    annotated.save(annotated_path)

    result["benchmark"] = benchmark
    result["input_image"] = str(image_path)
    result["annotated_image"] = str(
        annotated_path.resolve()
    )

    json_path.write_text(
        json.dumps(result, indent=2, allow_nan=False),
        encoding="utf-8",
    )

    print("\n" + "=" * 65)
    print("DETECTION RESULTS")
    print("=" * 65)

    print("Model:", result["model"])
    print("Device:", result["device"])
    print("Image size:", result["image_size"])
    print("Total objects:", result["total_objects"])

    print("\nClass counts:")

    for name, count in result["class_counts"].items():
        print(f"  {name}: {count}")

    print("\nIndividual detections:")

    for item in result["detections"]:

        print(
            f"  {item['class_name']}"
            f" | Confidence: {item['confidence']:.4f}"
            f" | Box: "
            f"{[round(v, 2) for v in item['bbox']]}"
        )

    print("\n" + "=" * 65)
    print("BENCHMARK RESULTS")
    print("=" * 65)

    for key, value in benchmark.items():
        print(f"{key}: {value}")

    print("\nSaved annotated image:")
    print(annotated_path.resolve())

    print("\nSaved JSON result:")
    print(json_path.resolve())

    print("\n[PASS] SSDLite inference completed.")

    if result["total_objects"] == 0:
        print(
            "[NOTE] No objects exceeded the "
            "selected confidence threshold."
        )


if __name__ == "__main__":
    main()
