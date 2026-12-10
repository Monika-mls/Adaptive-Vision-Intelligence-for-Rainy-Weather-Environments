"""Screen paired validation scenes for detection experiments."""

import argparse
import csv
import gc
import json
import time

from datetime import datetime
from pathlib import Path
from collections import Counter

import torch

from vision.pipeline.adaptive_vision import (
    make_detector,
    read_rgb,
)

from vision.severity_phase2.dataset import (
    DEFAULT_MANIFEST,
)


OUTPUT_ROOT = Path(
    "outputs/detection_scene_screening"
)

CLASSES = {
    "No Rain",
    "Light",
    "Medium",
    "Heavy",
}

TRAFFIC_CLASSES = {
    "person",
    "bicycle",
    "car",
    "motorcycle",
    "bus",
    "truck",
    "traffic light",
    "stop sign",
}


def resolve_image(path):

    path = Path(path)

    if path.is_file():

        return path.resolve()

    candidate = Path("datasets") / path

    if candidate.is_file():

        return candidate.resolve()

    raise FileNotFoundError(path)


def load_scenes(manifest):

    groups = {}

    with Path(manifest).open(
        encoding="utf-8-sig",
        newline="",
    ) as file:

        reader = csv.DictReader(file)

        for row in reader:

            if row["split"] != "validation":

                continue

            group = row["scene_group_id"]

            severity = row["severity"]

            images = groups.setdefault(
                group, {}
            )

            if severity in images:

                raise ValueError(
                    f"Duplicate severity: {group}"
                )

            images[severity] = str(
                resolve_image(
                    row["image_path"]
                )
            )

    if len(groups) != 110:

        raise ValueError(
            f"Expected 110 groups, found {len(groups)}"
        )

    for group, images in groups.items():

        if set(images) != CLASSES:

            raise ValueError(
                f"Incomplete scene: {group}"
            )

    return groups


def write_csv(path, records):

    if not records:

        return

    with path.open(
        "w",
        encoding="utf-8",
        newline="",
    ) as file:

        writer = csv.DictWriter(
            file,
            fieldnames=list(records[0]),
        )

        writer.writeheader()

        writer.writerows(records)


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--manifest",
        type=Path,
        default=DEFAULT_MANIFEST,
    )

    parser.add_argument(
        "--device",
        choices=("cpu", "cuda"),
        default="cuda",
    )

    parser.add_argument(
        "--detector",
        choices=("high", "320", "ssdlite"),
        default="high",
    )

    parser.add_argument(
        "--threshold",
        type=float,
        default=0.5,
    )

    parser.add_argument(
        "--limit",
        type=int,
        default=None,
    )

    args = parser.parse_args()

    if not 0 < args.threshold <= 1:

        raise ValueError(
            "Threshold must be between 0 and 1."
        )

    if args.limit is not None and args.limit < 1:

        raise ValueError(
            "Limit must be positive."
        )

    if (
        args.device == "cuda"
        and not torch.cuda.is_available()
    ):

        raise RuntimeError(
            "CUDA is unavailable."
        )

    groups = load_scenes(
        args.manifest
    )

    scenes = sorted(
        groups.items()
    )

    if args.limit is not None:

        scenes = scenes[:args.limit]

    output = OUTPUT_ROOT / (
        datetime.now().strftime(
            "%Y%m%d_%H%M%S_%f"
        )
    )

    output.mkdir(
        parents=True,
        exist_ok=False,
    )

    annotated_dir = (
        output / "annotated"
    )

    annotated_dir.mkdir()

    records = []

    details = []

    detector = None

    class_totals = Counter()

    started = time.perf_counter()

    status = "in_progress"

    error_message = None

    try:

        detector = make_detector(
            args.detector,
            args.device,
        )

        detector.warmup(
            iterations=2
        )

        for index, (group, paths) in enumerate(
            scenes,
            start=1,
        ):

            clean = read_rgb(
                paths["No Rain"]
            )

            result, annotated = detector.detect(
                source=clean,
                threshold=args.threshold,
            )

            detections = result["detections"]

            if result["image_size"] != list(clean.size):

                raise RuntimeError(
                    f"Unexpected detector dimensions: {group}"
                )

            if result["total_objects"] != len(detections):

                raise RuntimeError(
                    f"Detection count mismatch: {group}"
                )

            counts = Counter(
                detection["class_name"]
                for detection in detections
            )

            class_totals.update(
                counts
            )

            traffic_count = sum(

                count

                for name, count in counts.items()

                if name in TRAFFIC_CLASSES
            )

            confidence = (

                sum(
                    detection["confidence"]
                    for detection in detections
                ) / len(detections)

                if detections
                else None
            )

            scene_name = group.replace(
                ":", "_"
            )

            if detections:

                annotated.save(
                    annotated_dir /
                    f"{scene_name}.png"
                )

            record = {

                "scene_group_id": group,

                "width": clean.width,

                "height": clean.height,

                "reference_path":
                    paths["No Rain"],

                "light_path":
                    paths["Light"],

                "medium_path":
                    paths["Medium"],

                "heavy_path":
                    paths["Heavy"],

                "detection_count":
                    len(detections),

                "traffic_prediction_count":
                    traffic_count,

                "mean_confidence":
                    confidence,

                "class_counts":
                    json.dumps(
                        dict(counts)
                    ),

                "inference_seconds":
                    result["inference_seconds"],

                "peak_gpu_allocated_mib":
                    result.get(
                        "peak_gpu_allocated_mib"
                    ),
            }

            records.append(record)

            details.append({

                "scene_group_id": group,

                "image_paths": paths,

                "detector_result": result,
            })

            print(

                f"[{index}/{len(scenes)}]",

                group,

                "| Predictions:",
                len(detections),

                "| Traffic:",
                traffic_count,

                "| Classes:",
                dict(counts),
            )

        status = "completed"

    except Exception as error:

        status = "failed"

        error_message = str(error)

        raise

    finally:

        if detector is not None:

            detector.model = None

            del detector

        gc.collect()

        if args.device == "cuda":

            torch.cuda.empty_cache()

        ranked = sorted(

            records,

            key=lambda row: (

                -row["traffic_prediction_count"],

                -row["detection_count"],

                row["scene_group_id"],
            ),
        )

        write_csv(

            output / "scene_screening.csv",

            records,
        )

        write_csv(

            output / "ranked_scenes.csv",

            ranked,
        )

        report = {

            "status": status,

            "error": error_message,

            "manifest": str(
                args.manifest.resolve()
            ),

            "detector": args.detector,

            "device": args.device,

            "confidence_threshold":
                args.threshold,

            "requested_scenes":
                len(scenes),

            "processed_scenes":
                len(records),

            "scenes_with_predictions": sum(

                row["detection_count"] > 0

                for row in records
            ),

            "scenes_without_predictions": sum(

                row["detection_count"] == 0

                for row in records
            ),

            "scenes_with_traffic_predictions": sum(

                row["traffic_prediction_count"] > 0

                for row in records
            ),

            "total_predictions": sum(

                row["detection_count"]

                for row in records
            ),

            "class_totals":
                dict(class_totals),

            "elapsed_seconds":
                time.perf_counter() - started,

            "ground_truth_available": False,

            "training_performed": False,

            "test_split_used": False,

            "details": details,
        }

        (output / "report.json").write_text(

            json.dumps(

                report,

                indent=2,

                allow_nan=False,
            ),

            encoding="utf-8",
        )

        print("\nOutput:", output)

        print("Status:", status)

        print(

            "Scenes with predictions:",

            report["scenes_with_predictions"],
        )

        print(

            "Scenes with traffic predictions:",

            report["scenes_with_traffic_predictions"],
        )


if __name__ == "__main__":

    main()