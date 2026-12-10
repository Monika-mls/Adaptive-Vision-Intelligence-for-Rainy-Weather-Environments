
"""Diagnose Phase II severity prediction discrepancies."""

import argparse
import csv
import gc
import json
import math
import time

from pathlib import Path
from datetime import datetime

import torch

from vision.severity.predict import (
    preprocess_image,
)

from vision.severity_phase2.cache_finetuned_features import (
    load_finetuned_model,
)

from vision.deraining.phase2_policy import (
    select_restoration_policy,
)


CLASSES = (
    "No Rain",
    "Light",
    "Medium",
    "Heavy",
)

TOLERANCE = 2e-4

OUTPUT_ROOT = Path(
    "outputs/severity_parity_diagnostics"
)


def read_predictions(path):

    with Path(path).open(
        encoding="utf-8-sig",
        newline="",
    ) as file:

        reader = csv.DictReader(file)

        required = {
            "image_path",
            "scene_group_id",
            "actual_severity",
            "predicted_severity",
            "probability_0",
            "probability_1",
            "probability_2",
            "probability_3",
        }

        missing = required - set(
            reader.fieldnames or []
        )

        if missing:

            raise ValueError(
                f"Missing columns: {sorted(missing)}"
            )

        rows = list(reader)

    if len(rows) != 440:

        raise ValueError(
            f"Expected 440 predictions, found {len(rows)}"
        )

    paths = [
        row["image_path"]
        for row in rows
    ]

    if len(set(paths)) != len(paths):

        raise ValueError(
            "Duplicate image paths in CSV."
        )

    return rows


def select_indices(rows, scenes):

    indices = [
        index

        for index, row in enumerate(rows)

        if row["scene_group_id"] in scenes
    ]

    for scene in scenes:

        selected = [
            rows[index]
            for index in indices

            if rows[index]["scene_group_id"] == scene
        ]

        if (
            len(selected) != 4

            or {
                row["actual_severity"]
                for row in selected
            } != set(CLASSES)
        ):

            raise ValueError(
                f"Incomplete scene: {scene}"
            )

    return indices


def get_reference_probabilities(row):

    probabilities = [
        float(row[f"probability_{i}"])
        for i in range(4)
    ]

    if not all(
        math.isfinite(value)
        and 0 <= value <= 1

        for value in probabilities
    ):

        raise ValueError(
            "Invalid reference probabilities."
        )

    if not math.isclose(
        sum(probabilities),
        1.0,
        abs_tol=1e-5,
    ):

        raise ValueError(
            "Reference probabilities do not sum to one."
        )

    expected_label = CLASSES[
        max(
            range(4),
            key=probabilities.__getitem__,
        )
    ]

    if expected_label != row["predicted_severity"]:

        raise ValueError(
            "Saved probability and label mismatch."
        )

    return probabilities


def load_tensor(row):

    path = Path(
        row["image_path"]
    )

    if not path.is_file():

        raise FileNotFoundError(path)

    tensor, _ = preprocess_image(path)

    if tuple(tensor.shape) != (
        1, 3, 224, 224
    ):

        raise RuntimeError(
            f"Invalid tensor shape: {tensor.shape}"
        )

    if not torch.isfinite(tensor).all():

        raise RuntimeError(
            "Non-finite input tensor."
        )

    return tensor


def configure_precision(disable_tf32):

    if disable_tf32:

        torch.set_float32_matmul_precision(
            "highest"
        )

        torch.backends.cuda.matmul.allow_tf32 = False

        torch.backends.cudnn.allow_tf32 = False


def synchronize(device):

    if device.type == "cuda":

        torch.cuda.synchronize(device)


def clear_memory(device):

    gc.collect()

    if device.type == "cuda":

        torch.cuda.empty_cache()


@torch.inference_mode()
def run_configuration(
    name,
    rows,
    selected_indices,
    device,
    batch_size,
    disable_tf32,
):

    print("\n" + "=" * 65)

    print("Configuration:", name)

    print("Device:", device)

    print("Batch size:", batch_size)

    # Preserve the process's original settings.

    original_matmul_precision = (
        torch.get_float32_matmul_precision()
    )

    original_matmul_tf32 = (
        torch.backends.cuda.matmul.allow_tf32
    )

    original_cudnn_tf32 = (
        torch.backends.cudnn.allow_tf32
    )

    model = None

    checkpoint = None

    batch = None

    logits = None

    probabilities = None

    try:

        configure_precision(disable_tf32)

        settings = {
            "device": str(device),

            "batch_size": batch_size,

            "matmul_precision":
                torch.get_float32_matmul_precision(),

            "matmul_allow_tf32":
                torch.backends.cuda.matmul.allow_tf32,

            "cudnn_allow_tf32":
                torch.backends.cudnn.allow_tf32,

            "cudnn_benchmark":
                torch.backends.cudnn.benchmark,

            "cudnn_deterministic":
                torch.backends.cudnn.deterministic,
        }

        print("Settings:", settings)

        model, checkpoint = (
            load_finetuned_model(device)
        )

        if model.training:

            raise RuntimeError(
                "Model must be in evaluation mode."
            )

        # Recover exact batch boundaries from the
        # original CSV ordering.

        batch_starts = sorted({
            (index // batch_size) * batch_size

            for index in selected_indices
        })

        selected_set = set(selected_indices)

        results = []

        for start in batch_starts:

            end = min(
                start + batch_size,
                len(rows),
            )

            batch_indices = list(
                range(start, end)
            )

            batch = torch.cat(
                [
                    load_tensor(rows[index])

                    for index in batch_indices
                ],
                dim=0,
            ).to(device)

            synchronize(device)

            if device.type == "cuda":

                torch.cuda.reset_peak_memory_stats(
                    device
                )

            timer = time.perf_counter()

            logits = model(batch)

            if tuple(logits.shape) != (
                len(batch_indices), 4
            ):

                raise RuntimeError(
                    "Unexpected classifier output shape."
                )

            if not torch.isfinite(logits).all():

                raise RuntimeError(
                    "Non-finite logits."
                )

            probabilities = torch.softmax(
                logits,
                dim=1,
            ).cpu()

            synchronize(device)

            elapsed = (
                time.perf_counter() - timer
            )

            peak_memory = None

            if device.type == "cuda":

                peak_memory = (
                    torch.cuda.max_memory_allocated(
                        device
                    ) / 1024**2
                )

            for position, index in enumerate(
                batch_indices
            ):

                if index not in selected_set:

                    continue

                row = rows[index]

                saved = (
                    get_reference_probabilities(row)
                )

                live = probabilities[
                    position
                ].tolist()

                errors = [
                    abs(a - b)

                    for a, b in zip(saved, live)
                ]

                maximum_error = max(errors)

                saved_label = row[
                    "predicted_severity"
                ]

                live_label = CLASSES[
                    max(
                        range(4),
                        key=live.__getitem__,
                    )
                ]

                saved_balanced = (
                    select_restoration_policy(
                        saved,
                        policy="balanced",
                    )
                )

                live_balanced = (
                    select_restoration_policy(
                        live,
                        policy="balanced",
                    )
                )

                saved_assisted = (
                    select_restoration_policy(
                        saved,
                        policy="assisted",
                    )
                )

                live_assisted = (
                    select_restoration_policy(
                        live,
                        policy="assisted",
                    )
                )

                label_match = (
                    saved_label == live_label
                )

                balanced_match = (
                    saved_balanced["selected_model"]
                    ==
                    live_balanced["selected_model"]
                )

                assisted_match = (
                    saved_assisted["status"]
                    ==
                    live_assisted["status"]

                    and

                    saved_assisted["selected_model"]
                    ==
                    live_assisted["selected_model"]
                )

                probability_parity = (
                    maximum_error <= TOLERANCE
                )

                parity = (
                    label_match

                    and balanced_match

                    and assisted_match

                    and probability_parity
                )

                record = {
                    "configuration": name,

                    "scene_group_id":
                        row["scene_group_id"],

                    "actual_severity":
                        row["actual_severity"],

                    "image_path":
                        row["image_path"],

                    "csv_index": index,

                    "batch_start": start,

                    "batch_image_paths": [
                        rows[i]["image_path"]
                        for i in batch_indices
                    ],

                    "saved_prediction":
                        saved_label,

                    "live_prediction":
                        live_label,

                    "saved_probabilities":
                        saved,

                    "live_probabilities":
                        live,

                    "maximum_probability_error":
                        maximum_error,

                    "probability_parity":
                        probability_parity,

                    "label_match":
                        label_match,

                    "balanced_route_match":
                        balanced_match,

                    "assisted_decision_match":
                        assisted_match,

                    "saved_assisted_status":
                        saved_assisted["status"],

                    "live_assisted_status":
                        live_assisted["status"],

                    "saved_calibrated_confidence":
                        saved_assisted["confidence"],

                    "live_calibrated_confidence":
                        live_assisted["confidence"],

                    "batch_inference_seconds":
                        elapsed,

                    "peak_gpu_allocated_mib":
                        peak_memory,

                    "parity": parity,
                }

                results.append(record)

                print(
                    row["scene_group_id"],

                    "|", row["actual_severity"],

                    "| Error:",
                    f"{maximum_error:.9f}",

                    "| Label:", label_match,

                    "| Balanced:", balanced_match,

                    "| Assisted:", assisted_match,

                    "| Parity:", parity,
                )

        summary = {
            "configuration": name,

            "settings": settings,

            "images": len(results),

            "maximum_probability_error": max(
                row["maximum_probability_error"]
                for row in results
            ),

            "mean_maximum_probability_error": (
                sum(
                    row["maximum_probability_error"]
                    for row in results
                ) / len(results)
            ),

            "probability_matches": sum(
                row["probability_parity"]
                for row in results
            ),

            "label_matches": sum(
                row["label_match"]
                for row in results
            ),

            "balanced_route_matches": sum(
                row["balanced_route_match"]
                for row in results
            ),

            "assisted_decision_matches": sum(
                row["assisted_decision_match"]
                for row in results
            ),

            "complete_parity_matches": sum(
                row["parity"]
                for row in results
            ),
        }

        return summary, results

    finally:

        del model
        del checkpoint
        del batch
        del logits
        del probabilities

        clear_memory(device)

        torch.set_float32_matmul_precision(
            original_matmul_precision
        )

        torch.backends.cuda.matmul.allow_tf32 = (
            original_matmul_tf32
        )

        torch.backends.cudnn.allow_tf32 = (
            original_cudnn_tf32
        )


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--predictions",
        type=Path,
        required=True,
    )

    parser.add_argument(
        "--scenes",
        nargs="+",
        default=[
            "RealRain-1k:64",
            "RealRain-1k:831",
            "RealRain-1k:804",
        ],
    )

    args = parser.parse_args()

    if not torch.cuda.is_available():

        raise RuntimeError(
            "CUDA is required for this diagnostic."
        )

    rows = read_predictions(
        args.predictions
    )

    selected_indices = select_indices(
        rows,
        args.scenes,
    )

    output = OUTPUT_ROOT / (
        datetime.now().strftime(
            "%Y%m%d_%H%M%S_%f"
        )
    )

    output.mkdir(
        parents=True,
        exist_ok=False,
    )

    configurations = [
        ("A_cuda_single_default", "cuda", 1, False),

        ("B_cuda_batch4_default", "cuda", 4, False),

        ("C_cuda_single_tf32_off", "cuda", 1, True),

        ("D_cuda_batch4_tf32_off", "cuda", 4, True),

        ("E_cpu_single", "cpu", 1, True),
    ]

    summaries = []

    all_results = []

    report = {
        "status": "in_progress",

        "source_csv": str(
            args.predictions.resolve()
        ),

        "scenes": args.scenes,

        "selected_images": len(
            selected_indices
        ),

        "tolerance": TOLERANCE,

        "torch_version": str(
            torch.__version__
        ),

        "cuda_version": torch.version.cuda,

        "cudnn_version":
            torch.backends.cudnn.version(),

        "gpu": torch.cuda.get_device_name(0),

        "training_performed": False,
    }

    try:

        for name, device, batch_size, disable_tf32 in (
            configurations
        ):

            summary, results = run_configuration(
                name=name,
                rows=rows,
                selected_indices=selected_indices,
                device=torch.device(device),
                batch_size=batch_size,
                disable_tf32=disable_tf32,
            )

            summaries.append(summary)

            all_results.extend(results)

            report["summaries"] = summaries

            report["results"] = all_results

            (output / "diagnostic_report.json").write_text(
                json.dumps(
                    report,
                    indent=2,
                    allow_nan=False,
                ),
                encoding="utf-8",
            )

        report["status"] = "completed"

    except Exception as error:

        report["status"] = "failed"

        report["error"] = str(error)

        raise

    finally:

        report["summaries"] = summaries

        report["results"] = all_results

        (output / "diagnostic_report.json").write_text(
            json.dumps(
                report,
                indent=2,
                allow_nan=False,
            ),
            encoding="utf-8",
        )

        print("\nOutput:", output)

    print("\n" + "=" * 65)

    print("FINAL DIAGNOSTIC SUMMARY")

    print("=" * 65)

    for summary in summaries:

        print(
            json.dumps(
                summary,
                indent=2,
            )
        )

    print("\nStatus:", report["status"])

    print("No model training performed.")


if __name__ == "__main__":

    main()
