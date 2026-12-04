
"""Evaluate calibration and uncertainty-aware routing for E3."""

import argparse
import csv
import json

from datetime import datetime
from pathlib import Path

import numpy as np

from phase2_checks.optimize_severity_boundaries import (
    get_latest_input,
    load_input_report,
    load_predictions,
)

from vision.severity_phase2.calibration import (
    temperature_scale,
    fit_temperature,
    calibration_metrics,
)

from vision.severity_phase2.routing_policy import (
    fit_class_thresholds,
    acceptance_mask,
    evaluate_policy,
    evaluate_acceptance,
)

from vision.severity_phase2.severity_boundaries import (
    grouped_folds,
)

from vision.severity_phase2.model import (
    sha256_file,
)

from vision.severity_phase2.dataset import (
    CLASS_NAMES,
    DEFAULT_MANIFEST,
)

from vision.severity_phase2.train import (
    write_json,
)


OUTPUT_ROOT = Path(
    "outputs/severity_phase2/"
    "calibrated_routing"
)

FOLDS = 5
SEED = 42

TARGET_PRECISION = 0.85
BYPASS_PRECISION = 1.0
MINIMUM_MARGIN = 0.05
MINIMUM_SAMPLES = 10


def fit_policy(probabilities, labels):

    return fit_class_thresholds(
        probabilities,
        labels,

        target_precision=TARGET_PRECISION,

        bypass_precision=BYPASS_PRECISION,

        minimum_margin=MINIMUM_MARGIN,

        minimum_samples=MINIMUM_SAMPLES,
    )


def cross_validate(probabilities, labels, groups):

    folds = grouped_folds(
        groups,
        n_splits=FOLDS,
        seed=SEED,
    )

    calibrated_oof = np.full_like(
        probabilities,
        np.nan,
        dtype=np.float64,
    )

    accepted_oof = np.zeros(
        len(labels),
        dtype=bool,
    )

    uncalibrated_accepted_oof = np.zeros(
        len(labels),
        dtype=bool,
    )

    assignments = np.full(
        len(labels),
        -1,
        dtype=np.int64,
    )

    reports = []

    for number, (fit_idx, held_idx) in enumerate(
        folds,
        start=1,
    ):

        fit_probabilities = probabilities[fit_idx]

        fit_labels = labels[fit_idx]

        held_probabilities = probabilities[held_idx]

        held_labels = labels[held_idx]

        temperature_result = fit_temperature(
            fit_probabilities,
            fit_labels,
        )

        temperature = temperature_result[
            "temperature"
        ]

        calibrated_fit = temperature_scale(
            fit_probabilities,
            temperature,
        )

        calibrated_held = temperature_scale(
            held_probabilities,
            temperature,
        )

        policy = fit_policy(
            calibrated_fit,
            fit_labels,
        )

        raw_policy = fit_policy(
            fit_probabilities,
            fit_labels,
        )

        accepted = acceptance_mask(
            calibrated_held,
            policy["thresholds"],
            policy["minimum_margin"],
        )

        raw_accepted = acceptance_mask(
            held_probabilities,
            raw_policy["thresholds"],
            raw_policy["minimum_margin"],
        )

        if (assignments[held_idx] != -1).any():
            raise RuntimeError(
                "Duplicate held-out predictions."
            )

        if not np.array_equal(
            held_probabilities.argmax(axis=1),
            calibrated_held.argmax(axis=1),
        ):
            raise RuntimeError(
                "Calibration changed predictions."
            )

        calibrated_oof[held_idx] = calibrated_held

        accepted_oof[held_idx] = accepted

        uncalibrated_accepted_oof[
            held_idx
        ] = raw_accepted

        assignments[held_idx] = number

        routing = evaluate_acceptance(
            calibrated_held,
            held_labels,
            accepted,
        )

        reports.append({
            "fold": number,

            "fit_images": len(fit_idx),

            "held_out_images": len(held_idx),

            "temperature": temperature_result,

            "calibrated_policy": policy,

            "uncalibrated_policy": raw_policy,

            "raw_calibration_metrics":
                calibration_metrics(
                    held_probabilities,
                    held_labels,
                ),

            "calibrated_metrics":
                calibration_metrics(
                    calibrated_held,
                    held_labels,
                ),

            "held_out_routing": routing,

            "held_out_uncalibrated_routing":
                evaluate_acceptance(
                    held_probabilities,
                    held_labels,
                    raw_accepted,
                ),
        })

        accuracy = routing["accepted_accuracy"]

        formatted = (
            f"{accuracy * 100:.2f}%"
            if accuracy is not None
            else "N/A"
        )

        print(
            f"Fold {number}/{FOLDS} | "
            f"T={temperature:.4f} | "
            f"Thresholds={policy['thresholds']} | "
            f"Coverage={routing['coverage'] * 100:.2f}% | "
            f"Accepted accuracy={formatted}",
            flush=True,
        )

    if (
        (assignments < 0).any()
        or not np.isfinite(calibrated_oof).all()
    ):
        raise RuntimeError(
            "Incomplete out-of-fold predictions."
        )

    return {
        "calibrated_probabilities": calibrated_oof,

        "accepted": accepted_oof,

        "uncalibrated_accepted":
            uncalibrated_accepted_oof,

        "assignments": assignments,

        "fold_reports": reports,
    }


def print_routing(name, metrics):

    print("\n" + name)

    print(
        "Accepted:",
        metrics["accepted_count"],
        "/",
        metrics["total_images"],
    )

    print(
        f"Coverage: "
        f"{metrics['coverage'] * 100:.2f}%"
    )

    accuracy = metrics["accepted_accuracy"]

    print(
        "Accepted accuracy:",
        (
            f"{accuracy * 100:.2f}%"
            if accuracy is not None
            else "N/A"
        ),
    )

    print(
        "Blocked incorrect:",
        metrics["blocked_incorrect"],
    )

    print(
        "Blocked correct:",
        metrics["blocked_correct"],
    )

    print(
        "Incorrect bypass decisions:",
        metrics["unsafe_bypass_count"],
    )

    print(
        "Accepted Heavy underestimations:",
        metrics["accepted_heavy_underestimation"],
    )

    print(
        "Accepted Heavy to Light/No Rain:",
        metrics["accepted_heavy_to_light_or_clean"],
    )

    for name, values in metrics["per_class"].items():

        print(
            name,
            "| Accepted:",
            values["accepted_predictions"],
            "| Correct:",
            values["accepted_correct"],
            "| Precision:",
            values["accepted_precision"],
        )


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--input-dir",
        type=Path,
        default=None,
    )

    args = parser.parse_args()

    directory = (
        args.input_dir
        if args.input_dir is not None
        else get_latest_input()
    )

    source_report = load_input_report(
        directory
    )

    data = load_predictions(
        directory,
        "E3",
        source_report,
    )

    probabilities = data["probabilities"]

    labels = data["labels"]

    groups = data["groups"]

    checkpoint = Path(
        source_report["experiments"]["E3"]["checkpoint"]
    )

    protected_files = [
        checkpoint,

        DEFAULT_MANIFEST,

        directory / "paired_comparison.json",

        directory / "E3_predictions.csv",
    ]

    hashes = {
        str(path): sha256_file(path)

        for path in protected_files
    }

    print("=" * 65)

    print(
        "PHASE II - CALIBRATION AND ROUTING"
    )

    print("=" * 65)

    print("Classifier: E3")

    print("Validation images:", len(labels))

    print("Scene groups:", len(set(groups)))

    print("Training: DISABLED")

    cv = cross_validate(
        probabilities,
        labels,
        groups,
    )

    calibrated = cv["calibrated_probabilities"]

    original_metrics = calibration_metrics(
        probabilities,
        labels,
    )

    calibrated_metrics = calibration_metrics(
        calibrated,
        labels,
    )

    # Compare four routing approaches.

    routing = {
        "unconditional": evaluate_policy(
            probabilities,
            labels,
            [0, 0, 0, 0],
        ),

        "fixed_070": evaluate_policy(
            probabilities,
            labels,
            [0.70] * 4,
        ),

        "uncalibrated_class_specific_oof":
            evaluate_acceptance(
                probabilities,
                labels,
                cv["uncalibrated_accepted"],
            ),

        "calibrated_class_specific_oof":
            evaluate_acceptance(
                calibrated,
                labels,
                cv["accepted"],
            ),
    }

    # Fit a provisional deployment configuration
    # using the complete development dataset.
    # These are fitting results, not held-out results.

    final_temperature = fit_temperature(
        probabilities,
        labels,
    )

    final_calibrated = temperature_scale(
        probabilities,
        final_temperature["temperature"],
    )

    final_policy = fit_policy(
        final_calibrated,
        labels,
    )

    for path, original_hash in hashes.items():

        if sha256_file(Path(path)) != original_hash:
            raise RuntimeError(
                f"Protected file changed: {path}"
            )

    output = OUTPUT_ROOT / datetime.now().strftime(
        "%Y%m%d_%H%M%S_%f"
    )

    output.mkdir(
        parents=True,
        exist_ok=False,
    )

    report = {
        "status": "completed",

        "selected_classifier": "E3",

        "checkpoint": str(checkpoint),

        "checkpoint_sha256":
            sha256_file(checkpoint),

        "manifest_sha256":
            sha256_file(DEFAULT_MANIFEST),

        "source_directory": str(directory),

        "source_hashes": hashes,

        "class_order": list(CLASS_NAMES),

        "folds": FOLDS,

        "seed": SEED,

        "original_calibration":
            original_metrics,

        "out_of_fold_calibration":
            calibrated_metrics,

        "routing_comparison": routing,

        "fold_reports": cv["fold_reports"],

        "provisional_full_development_fit": {
            "temperature": final_temperature,
            "policy": final_policy,
        },

        "training_performed": False,

        "test_split_used": False,

        "limitations": [
            "Validation previously used for model selection.",

            "Grouped folds evaluate calibration and "
            "routing-policy fitting only.",

            "Medium labels are synthetic.",

            "Small accepted subsets can produce "
            "unstable precision estimates.",

            "Severity agreement is a proxy for routing "
            "quality, not measured restoration performance.",

            "Full-development configuration requires "
            "independent evaluation.",
        ],
    }

    write_json(
        output / "calibration_report.json",
        report,
    )

    # Save the provisional deployment configuration separately.

    deployment_config = {
        "status": "provisional_development_only",

        "architecture": "mobilenet_v3_small",

        "checkpoint": str(checkpoint),

        "checkpoint_sha256":
            sha256_file(checkpoint),

        "manifest_sha256":
            sha256_file(DEFAULT_MANIFEST),

        "classes": list(CLASS_NAMES),

        "preprocessing": "IMAGENET1K_V1",

        "temperature":
            final_temperature["temperature"],

        "thresholds":
            final_policy["thresholds"],

        "minimum_margin":
            final_policy["minimum_margin"],

        "independent_test_validated": False,
    }

    write_json(
        output / "routing_config.json",
        deployment_config,
    )

    prediction_rows = []

    for i, source in enumerate(data["rows"]):

        predicted = int(
            calibrated[i].argmax()
        )

        row = {
            "image_path": source["image_path"],

            "scene_group_id":
                source["scene_group_id"],

            "actual_severity":
                CLASS_NAMES[int(labels[i])],

            "predicted_severity":
                CLASS_NAMES[predicted],

            "fold": int(cv["assignments"][i]),

            "original_confidence":
                float(probabilities[i].max()),

            "calibrated_confidence":
                float(calibrated[i].max()),

            "accepted":
                bool(cv["accepted"][i]),

            "uncalibrated_policy_accepted":
                bool(cv["uncalibrated_accepted"][i]),

            "correct":
                predicted == int(labels[i]),
        }

        for k in range(4):

            row[f"probability_{k}"] = float(
                calibrated[i, k]
            )

        prediction_rows.append(row)

    with (
        output / "oof_predictions.csv"
    ).open(
        "w",
        encoding="utf-8",
        newline="",
    ) as file:

        writer = csv.DictWriter(
            file,
            fieldnames=list(prediction_rows[0]),
        )

        writer.writeheader()

        writer.writerows(prediction_rows)

    print("\nCALIBRATION COMPARISON")

    for name, metrics in (
        ("Original", original_metrics),
        ("Calibrated OOF", calibrated_metrics),
    ):

        print(
            name,

            "| NLL:",
            metrics["negative_log_likelihood"],

            "| ECE:",
            metrics["expected_calibration_error"],

            "| Brier:",
            metrics["brier_score"],
        )

    for name, metrics in routing.items():

        print_routing(name, metrics)

    print("\nPROVISIONAL CONFIGURATION")

    print(
        json.dumps(
            deployment_config,
            indent=2,
        )
    )

    print("\nOutput directory:", output)

    print("[PASS] Protected files unchanged.")

    print("[PASS] Grouped held-out evaluation completed.")

    print("No model training performed.")

    print("No test images accessed.")


if __name__ == "__main__":

    main()
