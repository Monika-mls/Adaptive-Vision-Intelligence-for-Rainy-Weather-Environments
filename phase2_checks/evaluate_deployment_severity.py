
"""Evaluate severity classification using live deployment inference."""

import argparse
import csv
import hashlib
import json
import math
import statistics
import time

from datetime import datetime
from pathlib import Path

import torch

from vision.severity_phase2.inference import (
    SeverityPredictor,
)

from vision.deraining.phase2_policy import (
    select_restoration_policy,
)

from vision.severity_phase2.metrics import (
    calculate_metrics,
)


CLASSES = (
    "No Rain",
    "Light",
    "Medium",
    "Heavy",
)

POLICIES = (
    "balanced",
    "performance",
    "assisted",
    "original",
)

TOLERANCE = 2e-4

OUTPUT_ROOT = Path(
    "outputs/deployment_severity"
)

CHECKPOINT = Path(
    "checkpoints/severity_phase2/"
    "finetune_run_01/best.pt"
)


def sha256_file(path):

    digest = hashlib.sha256()

    with Path(path).open("rb") as file:

        for chunk in iter(
            lambda: file.read(1024 * 1024),
            b"",
        ):

            digest.update(chunk)

    return digest.hexdigest()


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
            f"Expected 440 images, found {len(rows)}."
        )

    paths = [
        row["image_path"]
        for row in rows
    ]

    if len(set(paths)) != len(paths):

        raise ValueError(
            "Duplicate image paths."
        )

    groups = {}

    for row in rows:

        severity = row["actual_severity"]

        if severity not in CLASSES:

            raise ValueError(
                f"Invalid severity: {severity}"
            )

        group = row["scene_group_id"]

        groups.setdefault(
            group, []
        ).append(severity)

        if not Path(
            row["image_path"]
        ).is_file():

            raise FileNotFoundError(
                row["image_path"]
            )

    if len(groups) != 110:

        raise ValueError(
            f"Expected 110 scene groups, found {len(groups)}."
        )

    for group, severities in groups.items():

        if (
            len(severities) != 4

            or set(severities) != set(CLASSES)
        ):

            raise ValueError(
                f"Incomplete scene group: {group}"
            )

    return rows


def make_confusion_matrix(rows, prediction_key):

    matrix = [
        [0 for _ in CLASSES]
        for _ in CLASSES
    ]

    for row in rows:

        actual = CLASSES.index(
            row["actual_severity"]
        )

        predicted = CLASSES.index(
            row[prediction_key]
        )

        matrix[actual][predicted] += 1

    return torch.tensor(
        matrix,
        dtype=torch.int64,
    )


def binary_accuracy(rows, prediction_key):

    correct = 0

    for row in rows:

        actual_rain = (
            row["actual_severity"] != "No Rain"
        )

        predicted_rain = (
            row[prediction_key] != "No Rain"
        )

        correct += (
            actual_rain == predicted_rain
        )

    return correct / len(rows)


def probability_metrics(
    rows,
    probability_prefix,
    bins=15,
):

    confidences = []

    correctness = []

    nll_values = []

    brier_values = []

    for row in rows:

        probabilities = [
            float(
                row[f"{probability_prefix}{i}"]
            )

            for i in range(4)
        ]

        actual = CLASSES.index(
            row["actual_severity"]
        )

        predicted = max(
            range(4),
            key=probabilities.__getitem__,
        )

        confidences.append(
            probabilities[predicted]
        )

        correctness.append(
            int(actual == predicted)
        )

        nll_values.append(
            -math.log(
                max(
                    probabilities[actual],
                    1e-15,
                )
            )
        )

        brier_values.append(
            sum(
                (
                    probabilities[index]
                    - int(index == actual)
                ) ** 2

                for index in range(4)
            )
        )

    ece = 0.0

    for bin_index in range(bins):

        lower = bin_index / bins

        upper = (
            bin_index + 1
        ) / bins

        selected = [

            index

            for index, confidence in enumerate(
                confidences
            )

            if (
                lower <= confidence < upper

                or (
                    bin_index == bins - 1

                    and confidence == 1.0
                )
            )
        ]

        if not selected:

            continue

        accuracy = statistics.mean(
            correctness[index]
            for index in selected
        )

        confidence = statistics.mean(
            confidences[index]
            for index in selected
        )

        ece += (
            len(selected)
            / len(rows)
            * abs(accuracy - confidence)
        )

    return {

        "accuracy":
            statistics.mean(correctness),

        "mean_confidence":
            statistics.mean(confidences),

        "negative_log_likelihood":
            statistics.mean(nll_values),

        "brier_score":
            statistics.mean(brier_values),

        "expected_calibration_error":
            ece,

        "ece_bins": bins,
    }


def routing_summary(rows, prefix):

    accepted = [
        row
        for row in rows

        if row[
            f"{prefix}_assisted_status"
        ] == "accepted"
    ]

    accepted_correct = sum(

        row[f"{prefix}_prediction"]
        == row["actual_severity"]

        for row in accepted
    )

    unsafe_bypass = sum(

        row[f"{prefix}_assisted_model"]
        == "bypass"

        and row["actual_severity"] != "No Rain"

        for row in accepted
    )

    return {

        "total_images": len(rows),

        "accepted_count": len(accepted),

        "blocked_count": (
            len(rows) - len(accepted)
        ),

        "coverage": (
            len(accepted) / len(rows)
        ),

        "accepted_accuracy": (
            accepted_correct / len(accepted)
            if accepted
            else None
        ),

        "unsafe_bypass_count":
            unsafe_bypass,
    }


def write_csv(path, rows):

    if not rows:

        return

    with Path(path).open(
        "w",
        encoding="utf-8",
        newline="",
    ) as file:

        writer = csv.DictWriter(
            file,
            fieldnames=list(rows[0]),
        )

        writer.writeheader()

        writer.writerows(rows)


def write_json(path, report):

    Path(path).write_text(

        json.dumps(
            report,
            indent=2,
            allow_nan=False,
        ),

        encoding="utf-8",
    )


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--predictions",
        type=Path,
        required=True,
    )

    parser.add_argument(
        "--device",
        choices=("cpu", "cuda"),
        default="cuda",
    )

    args = parser.parse_args()

    rows = read_predictions(
        args.predictions
    )

    if not CHECKPOINT.is_file():

        raise FileNotFoundError(
            CHECKPOINT
        )

    checkpoint_hash = sha256_file(
        CHECKPOINT
    )

    source_hash = sha256_file(
        args.predictions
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

    report = {

        "status": "in_progress",

        "source_predictions": str(
            args.predictions.resolve()
        ),

        "source_sha256": source_hash,

        "checkpoint": str(
            CHECKPOINT.resolve()
        ),

        "checkpoint_sha256": checkpoint_hash,

        "device": args.device,

        "batch_size": 1,

        "torch_version": str(
            torch.__version__
        ),

        "cuda_version": torch.version.cuda,

        "cudnn_version":
            torch.backends.cudnn.version(),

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

        "training_performed": False,

        "test_split_used": False,

        "independent_test_validated": False,
    }

    results = []

    start = time.perf_counter()

    try:

        with SeverityPredictor(
            device=args.device
        ) as predictor:

            for index, row in enumerate(
                rows,
                start=1,
            ):

                result = predictor.predict(
                    row["image_path"],
                    policy="balanced",
                )

                decision = result["decision"]

                live = [

                    decision["raw_probabilities"][
                        name
                    ]

                    for name in CLASSES
                ]

                saved = [

                    float(
                        row[f"probability_{i}"]
                    )

                    for i in range(4)
                ]

                maximum_error = max(

                    abs(a - b)

                    for a, b in zip(
                        saved,
                        live,
                    )
                )

                saved_label = row[
                    "predicted_severity"
                ]

                live_label = decision[
                    "predicted_severity"
                ]

                record = {

                    "image_path":
                        row["image_path"],

                    "scene_group_id":
                        row["scene_group_id"],

                    "actual_severity":
                        row["actual_severity"],

                    "label_source":
                        row.get("label_source", ""),

                    "saved_prediction":
                        saved_label,

                    "live_prediction":
                        live_label,

                    "label_match": (
                        saved_label == live_label
                    ),

                    "maximum_probability_error":
                        maximum_error,

                    "probability_parity": (
                        maximum_error <= TOLERANCE
                    ),
                }

                for i, name in enumerate(CLASSES):

                    record[
                        f"saved_probability_{i}"
                    ] = saved[i]

                    record[
                        f"live_probability_{i}"
                    ] = live[i]

                    record[
                        f"live_calibrated_{i}"
                    ] = decision[
                        "calibrated_probabilities"
                    ][name]

                for policy in POLICIES:

                    saved_decision = (
                        select_restoration_policy(
                            saved,
                            policy=policy,
                        )
                    )

                    live_decision = (
                        select_restoration_policy(
                            live,
                            policy=policy,
                        )
                    )

                    record[
                        f"saved_{policy}_status"
                    ] = saved_decision["status"]

                    record[
                        f"live_{policy}_status"
                    ] = live_decision["status"]

                    record[
                        f"saved_{policy}_model"
                    ] = saved_decision[
                        "selected_model"
                    ]

                    record[
                        f"live_{policy}_model"
                    ] = live_decision[
                        "selected_model"
                    ]

                    record[
                        f"{policy}_decision_match"
                    ] = (

                        saved_decision["status"]
                        == live_decision["status"]

                        and

                        saved_decision["selected_model"]
                        == live_decision["selected_model"]
                    )

                results.append(record)

                if (
                    index % 10 == 0
                    or index == len(rows)
                ):

                    print(

                        f"[{index}/{len(rows)}]",

                        "| Label matches:",

                        sum(
                            r["label_match"]
                            for r in results
                        ),

                        "| Maximum error:",

                        f"{max(r['maximum_probability_error'] for r in results):.8f}",
                    )

        report["saved_metrics"] = calculate_metrics(
            make_confusion_matrix(
                results,
                "saved_prediction",
            )
        )

        report["live_metrics"] = calculate_metrics(
            make_confusion_matrix(
                results,
                "live_prediction",
            )
        )

        report["saved_binary_accuracy"] = (
            binary_accuracy(
                results,
                "saved_prediction",
            )
        )

        report["live_binary_accuracy"] = (
            binary_accuracy(
                results,
                "live_prediction",
            )
        )

        report["label_agreement"] = {

            "matches": sum(
                row["label_match"]
                for row in results
            ),

            "total": len(results),
        }

        report["probability_comparison"] = {

            "tolerance": TOLERANCE,

            "matches": sum(
                row["probability_parity"]
                for row in results
            ),

            "maximum_error": max(
                row["maximum_probability_error"]
                for row in results
            ),

            "mean_maximum_error": statistics.mean(
                row["maximum_probability_error"]
                for row in results
            ),
        }

        report["policy_agreement"] = {

            policy: {

                "matches": sum(
                    row[
                        f"{policy}_decision_match"
                    ]
                    for row in results
                ),

                "total": len(results),
            }

            for policy in POLICIES
        }

        report["saved_raw_calibration"] = (
            probability_metrics(
                results,
                "saved_probability_",
            )
        )

        report["live_raw_calibration"] = (
            probability_metrics(
                results,
                "live_probability_",
            )
        )

        report["live_existing_temperature_calibration"] = (
            probability_metrics(
                results,
                "live_calibrated_",
            )
        )

        report["saved_assisted_routing"] = (
            routing_summary(
                results,
                "saved",
            )
        )

        report["live_assisted_routing"] = (
            routing_summary(
                results,
                "live",
            )
        )

        report["status"] = "completed"

    except Exception as error:

        report["status"] = "failed"

        report["error"] = str(error)

        raise

    finally:

        report["processed_images"] = len(
            results
        )

        report["elapsed_seconds"] = (
            time.perf_counter() - start
        )

        report["checkpoint_preserved"] = (

            sha256_file(CHECKPOINT)
            == checkpoint_hash
        )

        report["source_predictions_preserved"] = (

            sha256_file(args.predictions)
            == source_hash
        )

        if not (
            report["checkpoint_preserved"]

            and report["source_predictions_preserved"]
        ):

            report["status"] = "integrity_failure"

        write_csv(
            output / "comparison.csv",
            results,
        )

        changed = [

            row for row in results

            if (

                not row["label_match"]

                or any(
                    not row[
                        f"{policy}_decision_match"
                    ]
                    for policy in POLICIES
                )
            )
        ]

        write_csv(
            output / "changed_decisions.csv",
            changed,
        )

        report["changed_decision_count"] = len(
            changed
        )

        if report["status"] == "completed":

            deployment_rows = []

            for row in results:

                probabilities = [

                    row[
                        f"live_probability_{i}"
                    ]

                    for i in range(4)
                ]

                deployment_row = {

                    "image_path":
                        row["image_path"],

                    "scene_group_id":
                        row["scene_group_id"],

                    "actual_severity":
                        row["actual_severity"],

                    "predicted_severity":
                        row["live_prediction"],

                    "label_source":
                        row["label_source"],

                    "severity_score": sum(
                        i * p
                        for i, p in enumerate(
                            probabilities
                        )
                    ),

                    "confidence":
                        max(probabilities),
                }

                for i in range(4):

                    deployment_row[
                        f"probability_{i}"
                    ] = probabilities[i]

                deployment_rows.append(
                    deployment_row
                )

            write_csv(

                output / "deployment_predictions.csv",

                deployment_rows,
            )

        write_json(
            output / "report.json",
            report,
        )

        print("\nOutput:", output)

        print("Status:", report["status"])

    print(
        json.dumps(
            report,
            indent=2,
        )
    )

    if report["status"] != "completed":

        raise SystemExit(1)


if __name__ == "__main__":

    main()
