
"""Evaluate same-scene severity ordering without training."""

import argparse
import csv
import time

from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path

import torch

from vision.severity_phase2.dataset import (
    CLASS_NAMES,
    CLASS_TO_INDEX,
    DEFAULT_MANIFEST,
    create_four_class_dataloader,
    load_verified_manifest,
)

from vision.severity_phase2.model import (
    DEFAULT_SOURCE_CHECKPOINT,
    create_four_class_model,
    sha256_file,
)

from vision.severity_phase2.metrics import (
    confusion_matrix,
    calculate_metrics,
)

from vision.severity_phase2.ordinal_metrics import (
    calculate_ordinal_metrics,
)

from vision.severity_phase2.train import write_json


CHECKPOINTS = {
    "E2-A": Path(
        "checkpoints/severity_phase2/"
        "cached_control_run_01/best.pt"
    ),
    "E3": Path(
        "checkpoints/severity_phase2/"
        "finetune_run_01/best.pt"
    ),
}

OUTPUT_ROOT = Path(
    "outputs/severity_phase2/paired_severity"
)

PAIRS = (
    ("No Rain", "Light"),
    ("No Rain", "Medium"),
    ("No Rain", "Heavy"),
    ("Light", "Medium"),
    ("Light", "Heavy"),
    ("Medium", "Heavy"),
)

EPSILON = 1e-6


def expected_severity(probabilities):

    probabilities = torch.as_tensor(
        probabilities,
        dtype=torch.float32,
    )

    if (
        probabilities.ndim != 2
        or probabilities.shape[1] != 4
    ):
        raise ValueError(
            "Expected probabilities of shape [N, 4]."
        )

    if not torch.isfinite(probabilities).all():
        raise ValueError("Non-finite probabilities.")

    if (probabilities < 0).any():
        raise ValueError("Negative probability.")

    if not torch.allclose(
        probabilities.sum(dim=1),
        torch.ones(
            len(probabilities),
            device=probabilities.device,
        ),
        atol=1e-6,
        rtol=1e-5,
    ):
        raise ValueError(
            "Probabilities must sum to one."
        )

    indices = torch.arange(
        4,
        dtype=probabilities.dtype,
        device=probabilities.device,
    )

    return (
        probabilities * indices
    ).sum(dim=1)


def group_scene_predictions(rows):

    groups = defaultdict(dict)

    for row in rows:

        group_id = row["scene_group_id"]

        severity = row["actual_severity"]

        if severity not in CLASS_NAMES:
            raise ValueError("Unknown severity.")

        if severity in groups[group_id]:

            raise ValueError(
                f"Multiple images of the same severity "
                f"in scene group {group_id}."
            )

        groups[group_id][severity] = row

    return dict(groups)


def compare_pair(low_score, high_score):

    difference = high_score - low_score

    if difference > EPSILON:

        return "correct"

    if difference < -EPSILON:

        return "reversed"

    return "tie"


def summarize_ordering(rows):

    groups = group_scene_predictions(rows)

    pair_counts = {
        pair: Counter()
        for pair in PAIRS
    }

    pair_differences = {
        pair: []
        for pair in PAIRS
    }

    complete_groups = 0

    correctly_ordered_groups = 0

    medium_between_endpoints = 0

    medium_triplet_count = 0

    scene_details = []

    for group_id, variants in sorted(
        groups.items()
    ):

        scores = {
            name: float(row["severity_score"])
            for name, row in variants.items()
        }

        result = {
            "scene_group_id": group_id,
        }

        for name in CLASS_NAMES:

            result[f"{name}_score"] = scores.get(
                name,
                "",
            )

        for low, high in PAIRS:

            key = f"{low}_to_{high}"

            if low not in scores or high not in scores:

                result[key] = "missing"

                continue

            outcome = compare_pair(
                scores[low],
                scores[high],
            )

            pair_counts[(low, high)][outcome] += 1

            pair_differences[(low, high)].append(
                scores[high] - scores[low]
            )

            result[key] = outcome

        if all(
            name in scores
            for name in CLASS_NAMES
        ):

            complete_groups += 1

            ordered = all(

                compare_pair(
                    scores[low],
                    scores[high],
                ) == "correct"

                for low, high in zip(
                    CLASS_NAMES[:-1],
                    CLASS_NAMES[1:],
                )
            )

            if ordered:
                correctly_ordered_groups += 1

            result["fully_ordered"] = ordered

        else:

            result["fully_ordered"] = ""

        if all(
            name in scores
            for name in ("Light", "Medium", "Heavy")
        ):

            medium_triplet_count += 1

            medium_valid = (

                compare_pair(
                    scores["Light"],
                    scores["Medium"],
                ) == "correct"

                and compare_pair(
                    scores["Medium"],
                    scores["Heavy"],
                ) == "correct"
            )

            if medium_valid:
                medium_between_endpoints += 1

            result["medium_between_endpoints"] = (
                medium_valid
            )

        else:

            result["medium_between_endpoints"] = ""

        scene_details.append(result)

    pair_summary = {}

    all_correct = 0
    all_pairs = 0

    for pair, counts in pair_counts.items():

        total = sum(counts.values())

        correct = counts["correct"]

        differences = pair_differences[pair]

        low, high = pair

        pair_summary[f"{low}_to_{high}"] = {
            "total": total,
            "correct": correct,
            "reversed": counts["reversed"],
            "ties": counts["tie"],
            "ordering_accuracy": (
                correct / total
                if total else None
            ),
            "mean_score_difference": (
                sum(differences) / total
                if total else None
            ),
        }

        all_correct += correct
        all_pairs += total

    summary = {
        "scene_groups": len(groups),

        "complete_four_class_groups":
            complete_groups,

        "correctly_ordered_groups":
            correctly_ordered_groups,

        "complete_ordering_accuracy": (
            correctly_ordered_groups
            / complete_groups
            if complete_groups else None
        ),

        "medium_triplets":
            medium_triplet_count,

        "medium_between_endpoints_count":
            medium_between_endpoints,

        "medium_between_endpoints_rate": (
            medium_between_endpoints
            / medium_triplet_count
            if medium_triplet_count else None
        ),

        "total_pairs": all_pairs,

        "correctly_ordered_pairs": all_correct,

        "overall_pairwise_accuracy": (
            all_correct / all_pairs
            if all_pairs else None
        ),

        "pairs": pair_summary,
    }

    return summary, scene_details


def load_model(name, device):

    path = CHECKPOINTS[name]

    checkpoint = torch.load(
        path,
        map_location="cpu",
        weights_only=True,
    )

    expected = {
        "architecture": "mobilenet_v3_small",
        "preprocessing": "IMAGENET1K_V1",
        "class_to_index": CLASS_TO_INDEX,

        "manifest_sha256":
            sha256_file(DEFAULT_MANIFEST),

        "source_checkpoint_sha256":
            sha256_file(DEFAULT_SOURCE_CHECKPOINT),
    }

    for key, value in expected.items():

        if checkpoint.get(key) != value:

            raise RuntimeError(
                f"Checkpoint metadata mismatch: {key}"
            )

    if tuple(checkpoint["classes"]) != CLASS_NAMES:

        raise RuntimeError("Class order mismatch.")

    model = create_four_class_model(
        device="cpu"
    )

    model.load_state_dict(
        checkpoint["model_state_dict"],
        strict=True,
    )

    model = model.to(device).eval()

    return model, checkpoint


@torch.inference_mode()
def evaluate_model(name, loader, device):

    path = CHECKPOINTS[name]

    original_hash = sha256_file(path)

    model, checkpoint = load_model(
        name,
        device,
    )

    rows = []

    matrix = torch.zeros(
        (4, 4),
        dtype=torch.long,
    )

    offset = 0

    start = time.perf_counter()

    for index, (images, labels) in enumerate(
        loader,
        start=1,
    ):

        images = images.to(device)

        logits = model(images)

        probabilities = torch.softmax(
            logits,
            dim=1,
        ).cpu()

        scores = expected_severity(
            probabilities
        )

        predictions = probabilities.argmax(
            dim=1
        )

        matrix += confusion_matrix(
            logits.cpu(),
            labels,
        )

        for j in range(len(labels)):

            sample = loader.dataset.samples[
                offset + j
            ]

            actual = int(labels[j])

            if actual != sample["label"]:

                raise RuntimeError(
                    "Dataset sample alignment mismatch."
                )

            row = {
                "image_path": str(sample["path"]),
                "scene_group_id":
                    sample["scene_group_id"],
                "actual_severity":
                    CLASS_NAMES[actual],
                "predicted_severity":
                    CLASS_NAMES[int(predictions[j])],
                "label_source":
                    sample["label_source"],
                "severity_score":
                    float(scores[j]),
                "confidence":
                    float(probabilities[j].max()),
            }

            for k in range(4):

                row[f"probability_{k}"] = float(
                    probabilities[j, k]
                )

            rows.append(row)

        offset += len(labels)

        if index % 25 == 0 or index == len(loader):

            print(
                f"{name}: "
                f"{offset}/{len(loader.dataset)} "
                "images processed",
                flush=True,
            )

    if offset != len(loader.dataset):

        raise RuntimeError(
            "Incomplete validation inference."
        )

    if device.type == "cuda":
        torch.cuda.synchronize()

    elapsed = time.perf_counter() - start

    standard = calculate_metrics(matrix)

    ordinal = calculate_ordinal_metrics(matrix)

    ordering, scene_details = summarize_ordering(
        rows
    )

    if sha256_file(path) != original_hash:

        raise RuntimeError(
            "Checkpoint changed during evaluation."
        )

    report = {
        "experiment": name,

        "checkpoint": str(path),

        "checkpoint_sha256": original_hash,

        "checkpoint_epoch": checkpoint["epoch"],

        "recorded_macro_f1":
            checkpoint["best_macro_f1"],

        "elapsed_seconds": elapsed,

        "classification": {
            **standard,
            **ordinal,
        },

        "ordering": ordering,
    }

    return report, rows, scene_details


def write_csv(path, rows):

    if not rows:
        raise ValueError("No CSV rows.")

    with path.open(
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


def print_report(report):

    metrics = report["classification"]

    ordering = report["ordering"]

    print("\n" + "=" * 65)

    print(
        "EXPERIMENT:",
        report["experiment"],
    )

    print("=" * 65)

    print(
        f"Accuracy: "
        f"{metrics['accuracy'] * 100:.2f}%"
    )

    print(
        f"Macro-F1: "
        f"{metrics['macro_f1']:.4f}"
    )

    print(
        "Complete scene groups:",
        ordering["complete_four_class_groups"],
    )

    print("\nPAIRWISE ORDERING")

    for name, pair in ordering["pairs"].items():

        accuracy = pair["ordering_accuracy"]

        formatted = (
            f"{accuracy * 100:.2f}%"
            if accuracy is not None
            else "N/A"
        )

        print(
            f"{name:<23} | "
            f"{pair['correct']}/{pair['total']} | "
            f"{formatted}"
        )

    for label, key in (
        (
            "Overall pairwise accuracy",
            "overall_pairwise_accuracy",
        ),
        (
            "Complete ordering accuracy",
            "complete_ordering_accuracy",
        ),
        (
            "Medium between Light and Heavy",
            "medium_between_endpoints_rate",
        ),
    ):

        value = ordering[key]

        formatted = (
            f"{value * 100:.2f}%"
            if value is not None
            else "N/A"
        )

        print(f"{label}: {formatted}")


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--device",
        choices=("cpu", "cuda"),
        default="cuda",
    )

    args = parser.parse_args()

    device = torch.device(args.device)

    if (
        device.type == "cuda"
        and not torch.cuda.is_available()
    ):

        raise RuntimeError("CUDA unavailable.")

    manifest_hash = sha256_file(
        DEFAULT_MANIFEST
    )

    source_hash = sha256_file(
        DEFAULT_SOURCE_CHECKPOINT
    )

    records = load_verified_manifest(
        DEFAULT_MANIFEST
    )

    validation_records = [
        row for row in records
        if row["split"] == "validation"
    ]

    # Verify exact source-scene pairing.
    # Linked scene groups alone do not guarantee
    # that different image IDs depict the same frame.

    grouped_ids = defaultdict(set)

    for row in validation_records:

        image_id = row["image_id"]

        if row["severity"] == "Medium":

            image_id = image_id.removesuffix(
                "_medium"
            )

        grouped_ids[row["scene_group_id"]].add(
            image_id
        )

    if any(
        len(ids) != 1
        for ids in grouped_ids.values()
    ):

        raise RuntimeError(
            "Some scene groups contain multiple "
            "source image IDs. Inspect before pairing."
        )

    loader = create_four_class_dataloader(
        manifest_path=DEFAULT_MANIFEST,
        split="validation",
        batch_size=4,
        shuffle=False,
        seed=42,
    )

    run_id = datetime.now().strftime(
        "%Y%m%d_%H%M%S_%f"
    )

    output = OUTPUT_ROOT / run_id

    output.mkdir(
        parents=True,
        exist_ok=False,
    )

    report = {
        "status": "completed",

        "manifest_sha256": manifest_hash,

        "validation_images":
            len(loader.dataset),

        "device": str(device),

        "training_performed": False,

        "test_split_used": False,

        "experiments": {},

        "limitations": [
            "Expected class index is not physical "
            "rainfall intensity.",

            "Medium Rain is synthetically generated.",

            "Pairwise metrics on the same scene "
            "are statistically dependent.",

            "Validation is used for development.",
        ],
    }

    for name in CHECKPOINTS:

        if device.type == "cuda":
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats()

        result, rows, scenes = evaluate_model(
            name,
            loader,
            device,
        )

        if device.type == "cuda":

            result["peak_gpu_allocated_mib"] = (
                torch.cuda.max_memory_allocated()
                / 1024**2
            )

        report["experiments"][name] = result

        write_csv(
            output / f"{name}_predictions.csv",
            rows,
        )

        write_csv(
            output / f"{name}_scene_ordering.csv",
            scenes,
        )

        print_report(result)

    if sha256_file(DEFAULT_MANIFEST) != manifest_hash:

        raise RuntimeError("Manifest changed.")

    if sha256_file(DEFAULT_SOURCE_CHECKPOINT) != source_hash:

        raise RuntimeError(
            "Phase I checkpoint changed."
        )

    write_json(
        output / "paired_comparison.json",
        report,
    )

    print("\n[PASS] Paired severity evaluation completed.")
    print("[PASS] Original checkpoints preserved.")
    print("Output:", output)
    print("No training performed.")
    print("No test images accessed.")


if __name__ == "__main__":
    main()
