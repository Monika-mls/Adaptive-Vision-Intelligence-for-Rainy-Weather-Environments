
"""Compare E1, E2-A and E2-B training results."""

import csv
import json

from pathlib import Path

from vision.severity_phase2.ordinal_metrics import (
    calculate_ordinal_metrics,
)

from vision.severity_phase2.train import (
    write_json,
)


ROOT = Path(
    "checkpoints/severity_phase2"
)

OUTPUT = Path(
    "outputs/severity_phase2/"
    "cached_experiment_comparison"
)

RUNS = {

    "E1": "baseline_run_01",

    "E2-A": "cached_control_run_01",

    "E2-B": "cached_ordinal_run_01",
}


def summarize_experiment(name, directory):

    path = (
        directory / "training_summary.json"
    )

    if not path.is_file():

        raise FileNotFoundError(path)

    summary = json.loads(
        path.read_text(
            encoding="utf-8"
        )
    )

    metrics = summary[
        "best_validation_metrics"
    ]

    ordinal = calculate_ordinal_metrics(

        metrics["confusion_matrix"]
    )

    history_path = directory / "history.jsonl"

    history = [

        json.loads(line)

        for line in history_path.read_text(
            encoding="utf-8"
        ).splitlines()

        if line.strip()
    ]

    loop_seconds = sum(

        row["training"]["elapsed_seconds"]

        + row["validation"]["elapsed_seconds"]

        for row in history
    )

    completed_epochs = len(history)

    return {

        "experiment": name,

        "status": summary["status"],

        "completed_epochs":
            completed_epochs,

        "best_epoch":
            summary["best_epoch"],

        "accuracy":
            metrics["accuracy"],

        "macro_f1":
            metrics["macro_f1"],

        "no_rain_recall":
            metrics["per_class"]["No Rain"]["recall"],

        "light_recall":
            metrics["per_class"]["Light"]["recall"],

        "medium_recall":
            metrics["per_class"]["Medium"]["recall"],

        "heavy_recall":
            metrics["per_class"]["Heavy"]["recall"],

        **ordinal,

        "training_validation_seconds":
            loop_seconds,

        "mean_epoch_seconds":
            loop_seconds / completed_epochs,

        "checkpoint":
            str(directory / "best.pt"),

        "confusion_matrix":
            metrics["confusion_matrix"],
    }


def main():

    results = [

        summarize_experiment(

            name,

            ROOT / directory,
        )

        for name, directory
        in RUNS.items()
    ]

    print("=" * 70)

    print(
        "PHASE II - CACHED EXPERIMENT COMPARISON"
    )

    print("=" * 70)

    for row in results:

        print(

            "\nEXPERIMENT:",

            row["experiment"],
        )

        print(

            "Status:",

            row["status"],
        )

        print(

            f"Accuracy: "
            f"{row['accuracy'] * 100:.2f}%"
        )

        print(

            f"Macro-F1: "
            f"{row['macro_f1']:.4f}"
        )

        print(

            f"Medium recall: "
            f"{row['medium_recall'] * 100:.2f}%"
        )

        print(

            f"Heavy recall: "
            f"{row['heavy_recall'] * 100:.2f}%"
        )

        print(

            f"Mean severity error: "
            f"{row['mean_absolute_severity_error']:.4f}"
        )

        print(

            f"Severe error rate: "
            f"{row['severe_misclassification_rate'] * 100:.2f}%"
        )

        print(

            f"Heavy underestimation: "
            f"{row['heavy_underestimation_rate'] * 100:.2f}%"
        )

        print(

            "Rainy images classified as No Rain:",

            row["rainy_to_clean_count"],
        )

        print(

            f"Mean epoch seconds: "
            f"{row['mean_epoch_seconds']:.2f}"
        )

    baseline = results[0]

    control = results[1]

    ordinal = results[2]

    speedups = {}

    for row in (control, ordinal):

        speedups[row["experiment"]] = (

            baseline["mean_epoch_seconds"]

            / row["mean_epoch_seconds"]
        )

    highest_f1 = max(

        results,

        key=lambda row: row["macro_f1"],
    )

    report = {

        "status": "comparison_completed",

        "experiments": results,

        "ordinal_vs_control": {

            "accuracy_difference":
                ordinal["accuracy"]
                - control["accuracy"],

            "macro_f1_difference":
                ordinal["macro_f1"]
                - control["macro_f1"],

            "medium_recall_difference":
                ordinal["medium_recall"]
                - control["medium_recall"],

            "heavy_recall_difference":
                ordinal["heavy_recall"]
                - control["heavy_recall"],

            "severe_error_rate_difference":
                ordinal["severe_misclassification_rate"]
                - control["severe_misclassification_rate"],
        },

        "per_epoch_loop_speedup": speedups,

        "highest_validation_macro_f1_experiment":
            highest_f1["experiment"],

        "limitations": [

            "Compares recorded validation results.",

            "No fresh checkpoint inference performed.",

            "One-time cache generation cost is excluded "
            "from per-epoch speedup.",

            "Natural Medium Rain generalization "
            "is not established.",

            "Highest Macro-F1 does not automatically "
            "establish the best restoration routing policy.",
        ],
    }

    OUTPUT.mkdir(
        parents=True,
        exist_ok=True,
    )

    write_json(

        OUTPUT / "comparison_report.json",

        report,
    )

    fields = [

        "experiment",

        "status",

        "completed_epochs",

        "best_epoch",

        "accuracy",

        "macro_f1",

        "no_rain_recall",

        "light_recall",

        "medium_recall",

        "heavy_recall",

        "mean_absolute_severity_error",

        "severe_misclassification_rate",

        "heavy_underestimation_rate",

        "rainy_to_clean_count",

        "mean_epoch_seconds",
    ]

    with (
        OUTPUT / "comparison.csv"
    ).open(

        "w",

        encoding="utf-8",

        newline="",

    ) as file:

        writer = csv.DictWriter(

            file,

            fieldnames=fields,

            extrasaction="ignore",
        )

        writer.writeheader()

        writer.writerows(results)

    print("\nORDINAL VS CONTROL")

    print(json.dumps(

        report["ordinal_vs_control"],

        indent=2,
    ))

    print("\nPER-EPOCH LOOP SPEEDUP")

    print(json.dumps(

        speedups,

        indent=2,
    ))

    print(

        "\nHighest recorded validation Macro-F1:",

        highest_f1["experiment"],
    )

    print("\nReport:", OUTPUT)

    print("No model training performed.")

    print("No test images accessed.")


if __name__ == "__main__":

    main()
