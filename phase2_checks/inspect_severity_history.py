
"""
Inspect existing Phase I severity training histories.

Read-only inspection:
- No model loading
- No GPU usage
- No training
- No checkpoint modification
"""

import json
import math
from pathlib import Path


ROOT = Path("checkpoints/severity")


ACCURACY_KEYS = {
    "val_accuracy",
    "val_acc",
    "validation_accuracy",
    "validation_acc",
    "accuracy",
    "acc",
}

F1_KEYS = {
    "val_macro_f1",
    "val_f1",
    "validation_macro_f1",
    "macro_f1",
    "f1_macro",
    "macro_f1_score",
    "f1",
}


def print_section(title):

    print("\n" + "=" * 70)
    print(title)
    print("=" * 70)


def flatten_dictionary(data, prefix=""):

    result = {}

    for key, value in data.items():

        full_key = (
            f"{prefix}.{key}"
            if prefix
            else key
        )

        if isinstance(value, dict):

            result.update(
                flatten_dictionary(
                    value,
                    full_key,
                )
            )

        else:

            result[full_key] = value

    return result


def find_metric(record, aliases):

    flat = flatten_dictionary(record)

    candidates = []

    for key, value in flat.items():

        if not isinstance(value, (int, float)):
            continue

        if isinstance(value, bool):
            continue

        if not math.isfinite(value):
            continue

        normalized = key.lower()
        leaf = normalized.split(".")[-1]

        if leaf not in aliases:
            continue

        # Avoid accidentally selecting training metrics.
        parts = normalized.split(".")

        is_training = any(
            part in {"train", "training"}
            or part.startswith("train_")
            for part in parts
        )

        if is_training:
            continue

        is_validation = any(
            part in {"val", "validation"}
            or part.startswith("val_")
            or part.startswith("validation_")
            for part in parts
        )

        if not is_validation:
            continue

        candidates.append(
            (key, float(value))
        )

    if not candidates:
        return None

    return candidates[0]


def read_history(path):

    records = []

    for line_number, line in enumerate(
        path.read_text(
            encoding="utf-8-sig"
        ).splitlines(),
        start=1,
    ):

        line = line.strip()

        if not line:
            continue

        try:

            record = json.loads(line)

            if isinstance(record, dict):
                records.append(record)

        except json.JSONDecodeError as error:

            print(
                f"[WARNING] Invalid JSON "
                f"at line {line_number}: {error}"
            )

    return records


def inspect_history(history_path):

    print_section(
        f"RUN: {history_path.parent}"
    )

    records = read_history(history_path)

    print("History:", history_path)
    print("Records:", len(records))

    checkpoint = history_path.parent / "best.pt"

    print(
        "Best checkpoint exists:",
        checkpoint.is_file(),
    )

    if not records:

        print("No valid records found.")
        return

    print("\nAvailable metric keys:")

    all_keys = set()

    for record in records:

        all_keys.update(
            flatten_dictionary(record).keys()
        )

    for key in sorted(all_keys):

        print(" ", key)

    print("\nFirst training record:")

    print(json.dumps(
        records[0],
        indent=2,
    ))

    print("\nLast training record:")

    print(json.dumps(
        records[-1],
        indent=2,
    ))

    accuracy_records = []
    f1_records = []

    for index, record in enumerate(
        records,
        start=1,
    ):

        epoch = record.get("epoch", index)

        accuracy = find_metric(
            record,
            ACCURACY_KEYS,
        )

        macro_f1 = find_metric(
            record,
            F1_KEYS,
        )

        if accuracy is not None:

            key, value = accuracy

            accuracy_records.append({
                "epoch": epoch,
                "metric": key,
                "value": value,
            })

        if macro_f1 is not None:

            key, value = macro_f1

            f1_records.append({
                "epoch": epoch,
                "metric": key,
                "value": value,
            })

    print("\nBest recorded validation accuracy:")

    if accuracy_records:

        best_accuracy = max(
            accuracy_records,
            key=lambda item: item["value"],
        )

        print(json.dumps(
            best_accuracy,
            indent=2,
        ))

    else:

        print("Metric not automatically identified.")

    print("\nBest recorded validation Macro-F1:")

    if f1_records:

        best_f1 = max(
            f1_records,
            key=lambda item: item["value"],
        )

        print(json.dumps(
            best_f1,
            indent=2,
        ))

    else:

        print("Metric not automatically identified.")

    config_path = (
        history_path.parent / "config.json"
    )

    if config_path.is_file():

        print("\nTraining configuration:")

        print(
            config_path.read_text(
                encoding="utf-8-sig"
            )
        )


def main():

    print_section(
        "PHASE II - SEVERITY CHECKPOINT INSPECTION"
    )

    if not ROOT.is_dir():

        raise FileNotFoundError(ROOT)

    histories = sorted(
        ROOT.rglob("history.jsonl")
    )

    print(
        "Training histories found:",
        len(histories),
    )

    for history in histories:

        inspect_history(history)

    print_section("INSPECTION COMPLETE")

    print("No models were loaded.")
    print("No training was performed.")
    print("No checkpoints were modified.")

    print(
        "Recorded best metrics must be checked "
        "against the checkpoint selection policy "
        "and dataset split."
    )


if __name__ == "__main__":

    main()
