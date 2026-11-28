
"""
Compare pretrained non-YOLO object detectors.

Phase II - Adaptive Vision Intelligence
"""

import argparse
import json
import statistics
from datetime import datetime
from pathlib import Path

import torch

from vision.detection.ssdlite_adapter import (
    SSDLiteDetector,
    validate_threshold,
    load_rgb_image,
)

from vision.detection.faster_rcnn_adapter import (
    FasterRCNNDetector,
)


MODEL_CHOICES = (
    "ssdlite",
    "faster320",
    "fasterhigh",
)


def parse_args():

    parser = argparse.ArgumentParser(
        description="Benchmark object detectors"
    )

    parser.add_argument(
        "--model",
        required=True,
        choices=MODEL_CHOICES,
    )

    parser.add_argument(
        "--image",
        required=True,
    )

    parser.add_argument(
        "--device",
        choices=["auto", "cpu", "cuda"],
        default="auto",
    )

    parser.add_argument(
        "--threshold",
        type=float,
        default=0.5,
    )

    parser.add_argument(
        "--runs",
        type=int,
        default=10,
    )

    parser.add_argument(
        "--warmup",
        type=int,
        default=3,
    )

    parser.add_argument(
        "--output-dir",
        default="outputs/detector_benchmark",
    )

    return parser.parse_args()


def create_detector(model_name, device):

    if model_name == "ssdlite":
        return SSDLiteDetector(
            device=device
        )

    if model_name == "faster320":
        return FasterRCNNDetector(
            device=device,
            variant="320",
        )

    if model_name == "fasterhigh":
        return FasterRCNNDetector(
            device=device,
            variant="high",
        )

    raise ValueError(
        f"Unsupported detector: {model_name}"
    )


def benchmark(args):

    threshold = validate_threshold(
        args.threshold
    )

    if args.runs < 1:
        raise ValueError(
            "Runs must be positive."
        )

    if args.warmup < 1:
        raise ValueError(
            "Warmup must be positive."
        )

    image_path = Path(args.image).resolve()

    if not image_path.is_file():
        raise FileNotFoundError(image_path)

    print("=" * 65)
    print("PHASE II - DETECTOR BENCHMARK")
    print("=" * 65)

    print("Model:", args.model)
    print("Image:", image_path)
    print("Requested device:", args.device)
    print("Threshold:", threshold)

    detector = create_detector(
        args.model,
        args.device,
    )

    print("\nModel loaded successfully.")
    print("Actual device:", detector.device)

    print(
        "Model load seconds:",
        round(detector.model_load_seconds, 4),
    )

    # Load actual image for realistic warmup.
    image = load_rgb_image(image_path)

    print("Image dimensions:", image.size)

    print("\nStarting warmup...")

    for index in range(args.warmup):

        detector.detect(
            image,
            threshold=threshold,
        )

        print(
            f"Warmup {index + 1}/"
            f"{args.warmup} complete"
        )

    detector.warmed_up = True

    inference_times = []
    total_times = []
    allocated_memory = []
    reserved_memory = []
    object_counts = []

    result = None
    annotated = None

    print("\nStarting measured runs...")

    for index in range(args.runs):

        result, annotated = detector.detect(
            source=image_path,
            threshold=threshold,
        )

        inference_times.append(
            result["inference_ms"]
        )

        total_times.append(
            result["total_seconds"] * 1000
        )

        object_counts.append(
            result["total_objects"]
        )

        allocated = result[
            "peak_gpu_allocated_mib"
        ]

        reserved = result[
            "peak_gpu_reserved_mib"
        ]

        if allocated is not None:
            allocated_memory.append(allocated)

        if reserved is not None:
            reserved_memory.append(reserved)

        print(
            f"Run {index + 1:02d}"
            f"/{args.runs:02d}"
            f" | {result['inference_ms']:.3f} ms"
            f" | Objects: "
            f"{result['total_objects']}"
        )

    mean_inference = statistics.mean(
        inference_times
    )

    mean_total = statistics.mean(
        total_times
    )

    metrics = {
        "runs": args.runs,

        "warmup_runs": args.warmup,

        "mean_inference_ms": round(
            mean_inference, 3
        ),

        "median_inference_ms": round(
            statistics.median(
                inference_times
            ), 3
        ),

        "min_inference_ms": min(
            inference_times
        ),

        "max_inference_ms": max(
            inference_times
        ),

        "std_inference_ms": round(
            statistics.pstdev(
                inference_times
            ), 3
        ),

        "mean_inference_fps": round(
            1000 / mean_inference, 3
        ) if mean_inference > 0 else None,

        "mean_total_ms": round(
            mean_total, 3
        ),

        "mean_total_fps": round(
            1000 / mean_total, 3
        ) if mean_total > 0 else None,

        "peak_gpu_allocated_mib": (
            max(allocated_memory)
            if allocated_memory else None
        ),

        "peak_gpu_reserved_mib": (
            max(reserved_memory)
            if reserved_memory else None
        ),

        "object_counts_per_run": (
            object_counts
        ),
    }

    run_id = datetime.now().strftime(
        "%Y%m%d_%H%M%S_%f"
    )

    output_dir = (
        Path(args.output_dir)
        / f"{args.model}_{run_id}"
    )

    output_dir.mkdir(
        parents=True,
        exist_ok=False,
    )

    annotated_path = (
        output_dir / "annotated.png"
    )

    result_path = (
        output_dir / "result.json"
    )

    annotated.save(annotated_path)

    result["benchmark"] = metrics
    result["input_image"] = str(image_path)
    result["model_key"] = args.model

    result["annotated_image"] = str(
        annotated_path.resolve()
    )

    result["environment"] = {
        "torch": torch.__version__,
        "cuda_runtime": torch.version.cuda,
        "cpu_threads": torch.get_num_threads(),
    }

    result_path.write_text(
        json.dumps(
            result,
            indent=2,
            allow_nan=False,
        ),
        encoding="utf-8",
    )

    print("\n" + "=" * 65)
    print("FINAL BENCHMARK RESULTS")
    print("=" * 65)

    print("Model:", result["model"])
    print("Device:", result["device"])
    print("Detections:", result["total_objects"])
    print("Class counts:", result["class_counts"])

    print("\nIndividual detections:")

    for item in result["detections"]:
        print(
            f"  {item['class_name']}"
            f" | "
            f"{item['confidence']:.4f}"
        )

    print("\nPerformance metrics:")

    for key, value in metrics.items():
        print(f"{key}: {value}")

    print("\nAnnotated image:")
    print(annotated_path.resolve())

    print("\nJSON report:")
    print(result_path.resolve())

    print("\n[PASS] Benchmark completed.")


def main():

    args = parse_args()

    try:

        benchmark(args)

    except torch.cuda.OutOfMemoryError:

        print("\n[FAILED] CUDA out of memory.")

        print(
            "Close other GPU applications "
            "and retry in a fresh process."
        )

        print(
            "Record this result before "
            "attempting CPU inference."
        )

        raise SystemExit(2)


if __name__ == "__main__":
    main()
