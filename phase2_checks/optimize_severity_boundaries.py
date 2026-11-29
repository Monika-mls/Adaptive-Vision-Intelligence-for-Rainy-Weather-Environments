
"""E4: Grouped cross-validation of severity decision boundaries."""

import argparse
import csv
import json
import time

from collections import Counter
from datetime import datetime
from pathlib import Path

import numpy as np

from vision.severity_phase2.dataset import (
    CLASS_NAMES,
    CLASS_TO_INDEX,
    DEFAULT_MANIFEST,
    DEFAULT_DATA_ROOT,
    load_verified_manifest,
    resolve_image_path,
)

from vision.severity_phase2.model import sha256_file

from vision.severity_phase2.severity_boundaries import (
    FIXED_THRESHOLDS,
    continuous_severity,
    predict_from_scores,
    evaluate_predictions,
    fit_thresholds,
    grouped_folds,
)

from vision.severity_phase2.train import write_json


INPUT_ROOT = Path(
    "outputs/severity_phase2/paired_severity"
)

OUTPUT_ROOT = Path(
    "outputs/severity_phase2/boundary_optimization"
)

EXPERIMENTS = ("E2-A", "E3")

SEED = 42

FOLDS = 5


def read_csv(path):

    with Path(path).open(
        "r",
        encoding="utf-8-sig",
        newline="",
    ) as file:

        rows = list(csv.DictReader(file))

    if not rows:
        raise ValueError(f"Empty CSV: {path}")

    return rows


def write_csv(path, rows):

    if not rows:
        raise ValueError("Cannot write empty CSV.")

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


def get_latest_input():

    directories = [
        path
        for path in INPUT_ROOT.iterdir()
        if path.is_dir()
        and (path / "paired_comparison.json").is_file()
    ]

    if not directories:
        raise FileNotFoundError(
            "No completed paired diagnostic found."
        )

    return max(
        directories,
        key=lambda path: path.name,
    )


def load_input_report(directory):

    report_path = (
        directory / "paired_comparison.json"
    )

    report = json.loads(
        report_path.read_text(encoding="utf-8")
    )

    if report["status"] != "completed":
        raise RuntimeError(
            "Paired diagnostic is incomplete."
        )

    if report["manifest_sha256"] != sha256_file(
        DEFAULT_MANIFEST
    ):
        raise RuntimeError("Manifest fingerprint mismatch.")

    if report["validation_images"] != 440:
        raise RuntimeError(
            "Unexpected validation dataset size."
        )

    if report["test_split_used"]:
        raise RuntimeError(
            "Unexpected test dataset access."
        )

    return report


def load_predictions(directory, experiment, source_report):

    path = directory / f"{experiment}_predictions.csv"

    rows = read_csv(path)

    expected = source_report["experiments"][experiment]

    checkpoint = Path(expected["checkpoint"])

    if sha256_file(checkpoint) != expected["checkpoint_sha256"]:
        raise RuntimeError(
            f"Checkpoint changed: {experiment}"
        )

    if len(rows) != source_report["validation_images"]:
        raise RuntimeError("Prediction count mismatch.")

    # Independently verify that every CSV record belongs
    # to the finalized validation manifest.

    manifest = load_verified_manifest(
        DEFAULT_MANIFEST
    )

    validation_rows = [
        row
        for row in manifest
        if row["split"] == "validation"
    ]

    expected_samples = {}

    for row in validation_rows:

        path_key = str(
            resolve_image_path(
                DEFAULT_DATA_ROOT,
                row["image_path"],
            )
        )

        if path_key in expected_samples:
            raise RuntimeError(
                "Duplicate manifest image path."
            )

        expected_samples[path_key] = (
            row["scene_group_id"],
            row["severity"],
            row["label_source"],
        )

    actual_samples = {}

    for row in rows:

        path_key = str(
            Path(row["image_path"]).resolve()
        )

        if path_key in actual_samples:
            raise RuntimeError(
                "Duplicate prediction image path."
            )

        actual_samples[path_key] = (
            row["scene_group_id"],
            row["actual_severity"],
            row["label_source"],
        )

    if actual_samples != expected_samples:
        raise RuntimeError(
            "Predictions do not match validation manifest."
        )

    labels = np.asarray(
        [
            CLASS_TO_INDEX[row["actual_severity"]]
            for row in rows
        ],
        dtype=np.int64,
    )

    probabilities = np.asarray(
        [
            [
                float(row[f"probability_{k}"])
                for k in range(4)
            ]
            for row in rows
        ],
        dtype=np.float64,
    )

    scores = continuous_severity(probabilities)

    recorded_scores = np.asarray(
        [
            float(row["severity_score"])
            for row in rows
        ]
    )

    if not np.allclose(
        scores,
        recorded_scores,
        atol=1e-6,
        rtol=1e-6,
    ):
        raise RuntimeError(
            "Recorded severity score mismatch."
        )

    groups = np.asarray(
        [
            row["scene_group_id"]
            for row in rows
        ]
    )

    counts = Counter(groups.tolist())

    if len(counts) != 110:
        raise RuntimeError(
            "Expected 110 scene groups."
        )

    if any(value != 4 for value in counts.values()):
        raise RuntimeError(
            "Incomplete validation scene group."
        )

    for group in counts:

        group_labels = labels[
            groups == group
        ]

        if set(group_labels.tolist()) != set(range(4)):
            raise RuntimeError(
                f"Invalid severity variants: {group}"
            )

    argmax_predictions = probabilities.argmax(
        axis=1
    )

    metrics = evaluate_predictions(
        labels,
        argmax_predictions,
    )

    recorded_matrix = expected[
        "classification"
    ]["confusion_matrix"]

    if metrics["confusion_matrix"] != recorded_matrix:
        raise RuntimeError(
            f"Original predictions differ: {experiment}"
        )

    return {
        "rows": rows,
        "labels": labels,
        "probabilities": probabilities,
        "scores": scores,
        "groups": groups,
        "checkpoint_sha256":
            expected["checkpoint_sha256"],
    }


def summarize_score_distributions(scores, labels):

    summary = {}

    for index, name in enumerate(CLASS_NAMES):

        selected = scores[
            labels == index
        ]

        summary[name] = {
            "count": len(selected),
            "minimum": float(selected.min()),
            "maximum": float(selected.max()),
            "mean": float(selected.mean()),
            "std": float(selected.std()),
            "q10": float(np.quantile(selected, 0.10)),
            "q25": float(np.quantile(selected, 0.25)),
            "median": float(np.median(selected)),
            "q75": float(np.quantile(selected, 0.75)),
            "q90": float(np.quantile(selected, 0.90)),
        }

    return summary


def cross_validate_thresholds(
    scores,
    labels,
    groups,
    step=0.05,
):

    folds = grouped_folds(
        groups,
        n_splits=FOLDS,
        seed=SEED,
    )

    out_of_fold_predictions = np.full(
        len(labels),
        -1,
        dtype=np.int64,
    )

    fold_assignments = np.full(
        len(labels),
        -1,
        dtype=np.int64,
    )

    fold_reports = []

    for fold_number, (
        fit_indices,
        held_out_indices,
    ) in enumerate(folds, start=1):

        fitted = fit_thresholds(
            scores[fit_indices],
            labels[fit_indices],
            step=step,
        )

        thresholds = fitted["thresholds"]

        predictions = predict_from_scores(
            scores[held_out_indices],
            thresholds,
        )

        if (
            out_of_fold_predictions[
                held_out_indices
            ] != -1
        ).any():
            raise RuntimeError(
                "Repeated held-out prediction."
            )

        out_of_fold_predictions[
            held_out_indices
        ] = predictions

        fold_assignments[
            held_out_indices
        ] = fold_number

        held_out_metrics = evaluate_predictions(
            labels[held_out_indices],
            predictions,
        )

        report = {
            "fold": fold_number,
            "fit_images": len(fit_indices),
            "held_out_images": len(held_out_indices),
            "fit_scene_groups": len(
                set(groups[fit_indices])
            ),
            "held_out_scene_groups": len(
                set(groups[held_out_indices])
            ),
            "thresholds": thresholds,
            "candidate_count": fitted["candidate_count"],
            "fitting_macro_f1":
                fitted["fitting_metrics"]["macro_f1"],
            "held_out_metrics": held_out_metrics,
        }

        fold_reports.append(report)

        print(
            f"Fold {fold_number}/{FOLDS} | "
            f"Thresholds: {thresholds} | "
            f"Held-out accuracy: "
            f"{held_out_metrics['accuracy'] * 100:.2f}% | "
            f"Macro-F1: "
            f"{held_out_metrics['macro_f1']:.4f}",
            flush=True,
        )

    if (out_of_fold_predictions < 0).any():
        raise RuntimeError(
            "Missing out-of-fold predictions."
        )

    if (fold_assignments < 0).any():
        raise RuntimeError(
            "Missing fold assignments."
        )

    combined_metrics = evaluate_predictions(
        labels,
        out_of_fold_predictions,
    )

    threshold_array = np.asarray(
        [
            row["thresholds"]
            for row in fold_reports
        ],
        dtype=np.float64,
    )

    return {
        "predictions": out_of_fold_predictions,
        "fold_assignments": fold_assignments,
        "fold_reports": fold_reports,
        "combined_metrics": combined_metrics,
        "threshold_stability": {
            "mean": threshold_array.mean(axis=0).tolist(),
            "std": threshold_array.std(axis=0).tolist(),
            "minimum": threshold_array.min(axis=0).tolist(),
            "maximum": threshold_array.max(axis=0).tolist(),
        },
    }


def print_metrics(name, metrics):

    print(f"\n{name}")

    print(
        f"Accuracy: "
        f"{metrics['accuracy'] * 100:.2f}%"
    )

    print(
        f"Macro-F1: "
        f"{metrics['macro_f1']:.4f}"
    )

    for class_name in CLASS_NAMES:

        values = metrics["per_class"][class_name]

        print(
            f"{class_name:<8} | "
            f"Recall: {values['recall'] * 100:.2f}% | "
            f"F1: {values['f1']:.4f}"
        )

    print(
        "Mean severity error:",
        round(
            metrics["mean_absolute_severity_error"],
            4,
        ),
    )

    print(
        "Severe errors:",
        metrics["severe_misclassification_count"],
    )

    print(
        "Heavy underestimation:",
        metrics["heavy_underestimation_count"],
    )

    print(
        "Rainy to No Rain:",
        metrics["rainy_to_clean_count"],
    )

    print("Confusion matrix:")

    for row in metrics["confusion_matrix"]:
        print(row)


def run_experiment(data, step):

    labels = data["labels"]
    scores = data["scores"]
    probabilities = data["probabilities"]
    groups = data["groups"]

    argmax_predictions = probabilities.argmax(
        axis=1
    )

    fixed_predictions = predict_from_scores(
        scores,
        FIXED_THRESHOLDS,
    )

    argmax_metrics = evaluate_predictions(
        labels,
        argmax_predictions,
    )

    fixed_metrics = evaluate_predictions(
        labels,
        fixed_predictions,
    )

    cv = cross_validate_thresholds(
        scores,
        labels,
        groups,
        step=step,
    )

    # Fit a final provisional threshold configuration
    # using all development validation images.
    #
    # These fitting metrics are NOT held-out results.

    final_fit = fit_thresholds(
        scores,
        labels,
        step=step,
    )

    distributions = summarize_score_distributions(
        scores,
        labels,
    )

    prediction_rows = []

    for index, original in enumerate(data["rows"]):

        prediction_rows.append({
            "image_path": original["image_path"],
            "scene_group_id": original["scene_group_id"],
            "actual_severity": original["actual_severity"],
            "label_source": original["label_source"],
            "severity_score": float(scores[index]),
            "fold": int(cv["fold_assignments"][index]),
            "argmax_prediction":
                CLASS_NAMES[int(argmax_predictions[index])],
            "fixed_prediction":
                CLASS_NAMES[int(fixed_predictions[index])],
            "optimized_oof_prediction":
                CLASS_NAMES[int(cv["predictions"][index])],
        })

    methods = {
        "argmax": argmax_metrics,
        "fixed_boundaries": fixed_metrics,
        "optimized_oof": cv["combined_metrics"],
    }

    for name, metrics in methods.items():
        print_metrics(name, metrics)

    print("\nSCORE DISTRIBUTIONS")

    for name, values in distributions.items():

        print(
            f"{name:<8} | "
            f"Mean: {values['mean']:.4f} | "
            f"Median: {values['median']:.4f} | "
            f"Q10: {values['q10']:.4f} | "
            f"Q90: {values['q90']:.4f}"
        )

    print(
        "\nProvisional full-development thresholds:",
        final_fit["thresholds"],
    )

    print(
        "Threshold standard deviations:",
        cv["threshold_stability"]["std"],
    )

    report = {
        "checkpoint_sha256":
            data["checkpoint_sha256"],
        "methods": methods,
        "score_distributions": distributions,
        "fold_reports": cv["fold_reports"],
        "threshold_stability":
            cv["threshold_stability"],
        "provisional_full_development_fit":
            final_fit,
        "macro_f1_improvement_oof": (
            cv["combined_metrics"]["macro_f1"]
            - argmax_metrics["macro_f1"]
        ),
        "accuracy_improvement_oof": (
            cv["combined_metrics"]["accuracy"]
            - argmax_metrics["accuracy"]
        ),
    }

    return report, prediction_rows


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--input-dir",
        type=Path,
        default=None,
    )

    parser.add_argument(
        "--step",
        type=float,
        default=0.05,
    )

    args = parser.parse_args()

    if not 0.02 <= args.step <= 0.5:
        raise ValueError(
            "Use a grid step between 0.02 and 0.5."
        )

    directory = (
        args.input_dir
        if args.input_dir is not None
        else get_latest_input()
    )

    source_report = load_input_report(directory)

    source_files = [
        directory / "paired_comparison.json",
        *[
            directory / f"{name}_predictions.csv"
            for name in EXPERIMENTS
        ],
        *[
            Path(
                source_report["experiments"][name]["checkpoint"]
            )
            for name in EXPERIMENTS
        ],
        DEFAULT_MANIFEST,
    ]

    original_hashes = {
        str(path): sha256_file(path)
        for path in source_files
    }

    output = OUTPUT_ROOT / datetime.now().strftime(
        "%Y%m%d_%H%M%S_%f"
    )

    start = time.perf_counter()

    print("=" * 70)
    print("PHASE II - SEVERITY BOUNDARY OPTIMIZATION")
    print("=" * 70)

    print("Source directory:", directory)
    print("Scene groups: 110")
    print("Images: 440")
    print("Cross-validation folds:", FOLDS)
    print("Threshold search step:", args.step)
    print("Neural network training: DISABLED")
    print("GPU inference: DISABLED")

    report = {
        "status": "completed",
        "experiment": "E4",
        "source_directory": str(directory),
        "source_hashes": original_hashes,
        "manifest_sha256":
            source_report["manifest_sha256"],
        "folds": FOLDS,
        "seed": SEED,
        "grid_step": args.step,
        "fixed_thresholds": list(FIXED_THRESHOLDS),
        "training_performed": False,
        "test_split_used": False,
        "experiments": {},
    }

    all_predictions = {}

    summary_rows = []

    reference_groups = None

    for experiment in EXPERIMENTS:

        print("\n" + "=" * 70)
        print("MODEL:", experiment)
        print("=" * 70)

        data = load_predictions(
            directory,
            experiment,
            source_report,
        )

        group_set = set(data["groups"])

        if reference_groups is None:
            reference_groups = group_set

        elif group_set != reference_groups:
            raise RuntimeError(
                "Model evaluation groups differ."
            )

        result, rows = run_experiment(
            data,
            args.step,
        )

        report["experiments"][experiment] = result

        all_predictions[experiment] = rows

        for method, metrics in result["methods"].items():

            summary_rows.append({
                "experiment": experiment,
                "method": method,
                "accuracy": metrics["accuracy"],
                "macro_f1": metrics["macro_f1"],
                "no_rain_recall":
                    metrics["per_class"]["No Rain"]["recall"],
                "light_recall":
                    metrics["per_class"]["Light"]["recall"],
                "medium_recall":
                    metrics["per_class"]["Medium"]["recall"],
                "heavy_recall":
                    metrics["per_class"]["Heavy"]["recall"],
                "mean_severity_error":
                    metrics["mean_absolute_severity_error"],
                "severe_error_count":
                    metrics["severe_misclassification_count"],
                "heavy_underestimation":
                    metrics["heavy_underestimation_count"],
                "rainy_to_clean_count":
                    metrics["rainy_to_clean_count"],
            })

    for path, original_hash in original_hashes.items():

        if sha256_file(Path(path)) != original_hash:
            raise RuntimeError(
                f"Protected source file changed: {path}"
            )

    report["elapsed_seconds"] = (
        time.perf_counter() - start
    )

    report["limitations"] = [
        "Validation was previously used for model selection.",
        "Grouped cross-validation evaluates threshold fitting only.",
        "Full-development fitting metrics are not held-out metrics.",
        "Medium Rain labels are synthetic.",
        "Severity scores are not physical rain intensity.",
        "Natural-rain generalization remains unverified.",
        "Probability confidence has not been calibrated.",
    ]

    output.mkdir(
        parents=True,
        exist_ok=False,
    )

    for experiment, rows in all_predictions.items():

        write_csv(
            output / f"{experiment}_predictions.csv",
            rows,
        )

    write_csv(
        output / "comparison.csv",
        summary_rows,
    )

    write_json(
        output / "boundary_report.json",
        report,
    )

    print("\n" + "=" * 70)
    print("E4 EXPERIMENT COMPLETE")
    print("=" * 70)

    for row in summary_rows:

        print(
            f"{row['experiment']:<5} | "
            f"{row['method']:<18} | "
            f"Accuracy: {row['accuracy'] * 100:.2f}% | "
            f"Macro-F1: {row['macro_f1']:.4f}"
        )

    print(
        "\nElapsed seconds:",
        report["elapsed_seconds"],
    )

    print("Output:", output)

    print("[PASS] All source files unchanged.")
    print("[PASS] Grouped held-out evaluation completed.")
    print("No neural network training performed.")
    print("No test images accessed.")


if __name__ == "__main__":
    main()
