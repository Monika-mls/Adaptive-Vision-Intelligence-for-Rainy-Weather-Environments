
"""E5: Cached four-class control and hierarchical classifier training."""

import argparse
import copy
import json
import math
import time

from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

from vision.severity_phase2.dataset import (
    CLASS_NAMES,
    CLASS_TO_INDEX,
    DEFAULT_MANIFEST,
)

from vision.severity_phase2.model import (
    DEFAULT_SOURCE_CHECKPOINT,
    sha256_file,
)

from vision.severity_phase2.cache_finetuned_features import (
    SOURCE,
    OUTPUT as CACHE_DIR,
    load_finetuned_model,
)

from vision.severity_phase2.cache_features import (
    verify_cache,
    backbone_fingerprint,
)

from vision.severity_phase2.hierarchical_model import (
    HierarchicalSeverityModel,
    hierarchical_loss,
    joint_log_probabilities,
)

from vision.severity_phase2.metrics import (
    confusion_matrix,
    calculate_metrics,
)

from vision.severity_phase2.ordinal_metrics import (
    calculate_ordinal_metrics,
)

from vision.severity_phase2.train_cached import (
    create_cached_loader,
)

from vision.severity_phase2.train import (
    EarlyStopping,
    set_seed,
    atomic_save_checkpoint,
    write_json,
    save_history,
    print_metrics,
)


OUTPUT_ROOT = Path(
    "checkpoints/severity_phase2"
)

RUNS = {
    "control": "finetuned_cached_control_run_01",
    "hierarchical": "hierarchical_run_01",
}

EXPECTED_COUNTS = {
    "train": [774, 782, 762, 782],
    "validation": [110, 110, 110, 110],
}


def load_verified_caches():

    report = json.loads(
        (CACHE_DIR / "cache_report.json").read_text(
            encoding="utf-8"
        )
    )

    if report["status"] != "cache_verified":
        raise RuntimeError("Cache not verified.")

    if report["test_split_used"]:
        raise RuntimeError("Unexpected test access.")

    metadata = report["metadata"]

    expected = {
        "architecture": "mobilenet_v3_small",

        "preprocessing": "IMAGENET1K_V1",

        "feature_dim": 576,

        "classes": list(CLASS_NAMES),

        "class_to_index": CLASS_TO_INDEX,

        "cache_type": "finetuned_global",

        "manifest_sha256":
            sha256_file(DEFAULT_MANIFEST),

        "source_checkpoint_sha256":
            sha256_file(DEFAULT_SOURCE_CHECKPOINT),

        "parent_checkpoint_sha256":
            sha256_file(SOURCE),
    }

    for key, value in expected.items():

        if metadata.get(key) != value:
            raise RuntimeError(
                f"Cache metadata mismatch: {key}"
            )

    caches = {}

    for split in ("train", "validation"):

        path = CACHE_DIR / f"{split}.pt"

        if sha256_file(path) != (
            report["splits"][split]["cache_sha256"]
        ):

            raise RuntimeError(
                f"Cache fingerprint mismatch: {split}"
            )

        payload = torch.load(
            path,
            map_location="cpu",
            weights_only=True,
        )

        verify_cache(
            payload,
            metadata,
            split,
        )

        counts = torch.bincount(
            payload["labels"],
            minlength=4,
        ).tolist()

        if counts != EXPECTED_COUNTS[split]:

            raise RuntimeError(
                f"Unexpected class distribution: {split}"
            )

        caches[split] = payload

    train_groups = {
        sample["scene_group_id"]
        for sample in caches["train"]["samples"]
    }

    val_groups = {
        sample["scene_group_id"]
        for sample in caches["validation"]["samples"]
    }

    if train_groups & val_groups:
        raise RuntimeError("Scene leakage detected.")

    return caches, report


def binary_metrics(matrix):

    matrix = torch.as_tensor(matrix)

    true_negative = int(matrix[0, 0])

    false_positive = int(
        matrix[0, 1:].sum()
    )

    false_negative = int(
        matrix[1:, 0].sum()
    )

    true_positive = int(
        matrix[1:, 1:].sum()
    )

    total = int(matrix.sum())

    return {
        "accuracy": (
            true_negative + true_positive
        ) / total,

        "rain_recall": (
            true_positive
            / max(1, true_positive + false_negative)
        ),

        "no_rain_recall": (
            true_negative
            / max(1, true_negative + false_positive)
        ),

        "rainy_to_clean": false_negative,

        "confusion_matrix": [
            [true_negative, false_positive],
            [false_negative, true_positive],
        ],
    }


def run_epoch(
    head,
    loader,
    device,
    hierarchical,
    optimizer=None,
):

    training = optimizer is not None

    head.train(training)

    matrix = torch.zeros(
        (4, 4),
        dtype=torch.long,
    )

    binary_matrix = torch.zeros(
        (2, 2),
        dtype=torch.long,
    )

    intensity_matrix = torch.zeros(
        (3, 3),
        dtype=torch.long,
    )

    total_images = 0
    total_rainy = 0
    total_loss = 0.0
    total_rain_loss = 0.0
    total_severity_loss = 0.0

    start = time.perf_counter()

    with torch.set_grad_enabled(training):

        for features, labels in loader:

            features = features.to(device)
            labels = labels.to(device)

            if training:

                optimizer.zero_grad(
                    set_to_none=True
                )

            rainy_mask = labels > 0

            if hierarchical:

                rain_logits, severity_logits = (
                    head(features)
                )

                losses = hierarchical_loss(
                    rain_logits,
                    severity_logits,
                    labels,
                )

                loss = losses["total_loss"]

                log_probabilities = (
                    joint_log_probabilities(
                        rain_logits,
                        severity_logits,
                    )
                )

                # Head-specific binary predictions.

                binary_predictions = (
                    rain_logits.argmax(dim=1)
                )

                intensity_predictions = (
                    severity_logits.argmax(dim=1)
                )

                total_rain_loss += (
                    losses["rain_loss"].item()
                    * len(labels)
                )

                total_severity_loss += (
                    losses["severity_loss"].item()
                    * losses["rainy_count"]
                )

            else:

                logits = head(features)

                loss = F.cross_entropy(
                    logits,
                    labels,
                )

                log_probabilities = (
                    F.log_softmax(logits, dim=1)
                )

                # Binary probabilities derived from
                # the four-class probability distribution.

                probabilities = (
                    log_probabilities.detach().exp()
                )

                binary_predictions = (
                    probabilities[:, 1:].sum(dim=1)
                    > probabilities[:, 0]
                ).long()

                intensity_predictions = (
                    logits[:, 1:].argmax(dim=1)
                )

            if not torch.isfinite(loss).item():

                raise RuntimeError(
                    "Non-finite training loss."
                )

            if training:

                loss.backward()

                optimizer.step()

            count = len(labels)

            rainy_count = int(
                rainy_mask.sum().item()
            )

            total_images += count
            total_rainy += rainy_count

            total_loss += (
                loss.detach().item() * count
            )

            matrix += confusion_matrix(
                log_probabilities.detach(),
                labels,
            )

            binary_encoded = (
                rainy_mask.long() * 2
                + binary_predictions
            )

            binary_matrix += torch.bincount(
                binary_encoded,
                minlength=4,
            ).reshape(2, 2).cpu()

            if rainy_count:

                severity_encoded = (
                    (labels[rainy_mask] - 1) * 3
                    + intensity_predictions[rainy_mask]
                )

                intensity_matrix += torch.bincount(
                    severity_encoded,
                    minlength=9,
                ).reshape(3, 3).cpu()

    if not total_images:

        raise RuntimeError("Empty dataset split.")

    if device.type == "cuda":

        torch.cuda.synchronize()

    elapsed = time.perf_counter() - start

    standard = calculate_metrics(matrix)

    ordinal = calculate_ordinal_metrics(matrix)

    return {
        "loss": total_loss / total_images,

        "rain_loss": (
            total_rain_loss / total_images
            if hierarchical else None
        ),

        "conditional_severity_loss": (
            total_severity_loss / total_rainy
            if hierarchical and total_rainy else None
        ),

        "elapsed_seconds": elapsed,

        "images_per_second": (
            total_images / elapsed
            if elapsed > 0 else None
        ),

        **standard,

        **ordinal,

        "derived_binary_metrics":
            binary_metrics(matrix),

        "binary_head_accuracy": (
            int(binary_matrix.diag().sum())
            / total_images
        ),

        "binary_head_confusion_matrix":
            binary_matrix.tolist(),

        "conditional_intensity_accuracy": (
            int(intensity_matrix.diag().sum())
            / total_rainy
            if total_rainy else None
        ),

        "conditional_intensity_confusion_matrix":
            intensity_matrix.tolist(),
    }


def execute(args, caches, cache_report):

    hierarchical = (
        args.experiment == "hierarchical"
    )

    experiment_name = (
        "E5-B" if hierarchical else "E5-A"
    )

    output = (
        OUTPUT_ROOT / RUNS[args.experiment]
    )

    if output.exists():

        raise FileExistsError(
            f"Run already exists: {output}"
        )

    device = torch.device(args.device)

    protected_paths = [
        SOURCE,
        DEFAULT_SOURCE_CHECKPOINT,
        DEFAULT_MANIFEST,
        CACHE_DIR / "train.pt",
        CACHE_DIR / "validation.pt",
        CACHE_DIR / "cache_report.json",
    ]

    protected_hashes = {
        str(path): sha256_file(path)
        for path in protected_paths
    }

    set_seed(args.seed)

    source_model, source_checkpoint = (
        load_finetuned_model("cpu")
    )

    expected_backbone = (
        cache_report["metadata"]["backbone_sha256"]
    )

    if backbone_fingerprint(source_model) != expected_backbone:

        raise RuntimeError(
            "Fine-tuned backbone fingerprint mismatch."
        )

    train_loader = create_cached_loader(
        caches["train"],
        batch_size=args.batch_size,
        shuffle=True,
        seed=args.seed,
    )

    val_loader = create_cached_loader(
        caches["validation"],
        batch_size=args.batch_size,
        shuffle=False,
        seed=args.seed,
    )

    # Reproduce E3 using its cached features first.

    baseline_head = copy.deepcopy(
        source_model.model.classifier
    ).to(device)

    baseline_metrics = run_epoch(
        baseline_head,
        val_loader,
        device,
        hierarchical=False,
    )

    del baseline_head

    if abs(
        baseline_metrics["macro_f1"]
        - source_checkpoint["best_macro_f1"]
    ) > 0.005:

        raise RuntimeError(
            "Cached E3 baseline does not reproduce "
            "the source checkpoint."
        )

    print("\nE3 CACHED BASELINE")

    print_metrics(baseline_metrics)

    if hierarchical:

        complete_model = HierarchicalSeverityModel(
            source_model
        )

        head = complete_model.head.to(device)

    else:

        complete_model = source_model

        head = complete_model.model.classifier.to(
            device
        )

        for parameter in head.parameters():

            parameter.requires_grad_(True)

    optimizer = torch.optim.AdamW(
        head.parameters(),
        lr=args.learning_rate,
        weight_decay=1e-4,
    )

    trainable_parameters = sum(
        parameter.numel()
        for parameter in head.parameters()
        if parameter.requires_grad
    )

    settings = {
        "experiment": experiment_name,

        "architecture": "mobilenet_v3_small",

        "classifier_type": args.experiment,

        "batch_size": args.batch_size,

        "epochs": args.epochs,

        "learning_rate": args.learning_rate,

        "patience": args.patience,

        "weight_decay": 1e-4,

        "seed": args.seed,

        "device": str(device),

        "trainable_parameters": trainable_parameters,

        "classes": list(CLASS_NAMES),

        "cache_metadata": cache_report["metadata"],

        "protected_hashes": protected_hashes,
    }

    def checkpoint(epoch, metrics):

        return {
            "epoch": epoch,

            "architecture": "mobilenet_v3_small",

            "preprocessing": "IMAGENET1K_V1",

            "experiment_type": (
                "phase2_hierarchical"
                if hierarchical
                else "phase2_finetuned_cached_control"
            ),

            "output_type": (
                "joint_log_probabilities"
                if hierarchical else "logits"
            ),

            "classes": list(CLASS_NAMES),

            "class_to_index": CLASS_TO_INDEX,

            "backbone_frozen": True,

            "model_state_dict": {
                key: value.detach().cpu().clone()
                for key, value
                in complete_model.state_dict().items()
            },

            "best_macro_f1": metrics["macro_f1"],

            "validation_metrics": metrics,

            "manifest_sha256":
                sha256_file(DEFAULT_MANIFEST),

            "source_checkpoint_sha256":
                sha256_file(DEFAULT_SOURCE_CHECKPOINT),

            "parent_checkpoint_sha256":
                sha256_file(SOURCE),

            "config": settings,
        }

    output.mkdir(
        parents=True,
        exist_ok=False,
    )

    write_json(
        output / "config.json",
        settings,
    )

    write_json(
        output / "starting_e3_metrics.json",
        baseline_metrics,
    )

    stopper = EarlyStopping(
        patience=args.patience,
        min_delta=1e-4,
    )

    history = []

    best_payload = None
    best_metrics = None

    # For the control, retain epoch zero if further
    # classifier training fails to improve E3.

    if not hierarchical:

        stopper.step(
            baseline_metrics["macro_f1"],
            0,
        )

        best_metrics = baseline_metrics

        best_payload = checkpoint(
            0,
            baseline_metrics,
        )

        atomic_save_checkpoint(
            output / "best.pt",
            best_payload,
        )

    print("\n" + "=" * 65)
    print(experiment_name, "- CACHED TRAINING")
    print("=" * 65)

    print("Device:", device)
    print("Trainable parameters:", trainable_parameters)
    print("Hierarchical:", hierarchical)
    print("Backbone: FROZEN")

    stop_reason = "maximum_epochs_reached"

    total_start = time.perf_counter()

    try:

        for epoch in range(1, args.epochs + 1):

            epoch_seed = args.seed + epoch

            set_seed(epoch_seed)

            train_loader.generator.manual_seed(
                epoch_seed
            )

            val_loader.generator.manual_seed(
                epoch_seed
            )

            if device.type == "cuda":

                torch.cuda.reset_peak_memory_stats()

            training = run_epoch(
                head,
                train_loader,
                device,
                hierarchical,
                optimizer,
            )

            validation = run_epoch(
                head,
                val_loader,
                device,
                hierarchical,
            )

            improved, should_stop = stopper.step(
                validation["macro_f1"],
                epoch,
            )

            peak = None

            if device.type == "cuda":

                peak = (
                    torch.cuda.max_memory_allocated()
                    / 1024**2
                )

            record = {
                "epoch": epoch,

                "training": training,

                "validation": validation,

                "best_epoch": stopper.best_epoch,

                "best_macro_f1": stopper.best,

                "early_stopping_counter":
                    stopper.counter,

                "peak_gpu_allocated_mib": peak,
            }

            history.append(record)

            if improved:

                best_metrics = validation

                best_payload = checkpoint(
                    epoch,
                    validation,
                )

            atomic_save_checkpoint(
                output / "last.pt",
                {
                    "epoch": epoch,

                    "model_state_dict":
                        complete_model.state_dict(),

                    "optimizer_state_dict":
                        optimizer.state_dict(),

                    "history": history,

                    "early_stopping":
                        stopper.state_dict(),

                    "best_checkpoint":
                        best_payload,
                },
            )

            if improved:

                atomic_save_checkpoint(
                    output / "best.pt",
                    best_payload,
                )

            save_history(
                output,
                history,
            )

            print(
                f"\nEPOCH {epoch}/{args.epochs}"
            )

            print(
                f"Training loss: "
                f"{training['loss']:.4f}"
            )

            print(
                f"Validation loss: "
                f"{validation['loss']:.4f}"
            )

            print_metrics(validation)

            print(
                "Binary head accuracy:",
                validation["binary_head_accuracy"],
            )

            print(
                "Conditional intensity accuracy:",
                validation["conditional_intensity_accuracy"],
            )

            print(
                "Rainy to No Rain:",
                validation["rainy_to_clean_count"],
            )

            print(
                "Heavy underestimation:",
                validation["heavy_underestimation_count"],
            )

            print("Peak VRAM MiB:", peak)

            print("Best epoch:", stopper.best_epoch)

            print(
                f"Patience: "
                f"{stopper.counter}/{args.patience}",
                flush=True,
            )

            if should_stop:

                stop_reason = "early_stopping"

                break

    except KeyboardInterrupt:

        stop_reason = "interrupted"

        print("\nTraining interrupted.")

    finally:

        for path, original_hash in protected_hashes.items():

            if sha256_file(Path(path)) != original_hash:

                raise RuntimeError(
                    f"Protected file changed: {path}"
                )

        # The backbone is never executed or optimized
        # during cached-head training.

        trained_backbone = (
            complete_model.backbone
            if hierarchical
            else complete_model.model.features
        )

        original_backbone = (
            source_checkpoint["model_state_dict"]
        )

        for name, value in trained_backbone.state_dict().items():

            source_key = f"model.features.{name}"

            if not torch.equal(
                value.detach().cpu(),
                original_backbone[source_key],
            ):

                raise RuntimeError(
                    f"Backbone changed: {name}"
                )

    # Recover completed epochs from the saved checkpoint.

    last_path = output / "last.pt"

    if last_path.exists():

        completed = torch.load(
            last_path,
            map_location="cpu",
            weights_only=True,
        )

        history = completed["history"]

        best_payload = completed["best_checkpoint"]

    elif not hierarchical:

        history = []

        best_payload = torch.load(
            output / "best.pt",
            map_location="cpu",
            weights_only=True,
        )

    else:

        print("No completed training epoch available.")

        return

    best_metrics = best_payload["validation_metrics"]

    atomic_save_checkpoint(
        output / "best.pt",
        best_payload,
    )

    save_history(
        output,
        history,
    )

    summary = {
        "status": stop_reason,

        "experiment": experiment_name,

        "classifier_type": args.experiment,

        "completed_epochs": len(history),

        "best_epoch": best_payload["epoch"],

        "best_validation_accuracy":
            best_metrics["accuracy"],

        "best_validation_macro_f1":
            best_metrics["macro_f1"],

        "best_validation_metrics": best_metrics,

        "starting_e3_metrics": baseline_metrics,

        "macro_f1_improvement": (
            best_metrics["macro_f1"]
            - baseline_metrics["macro_f1"]
        ),

        "accuracy_improvement": (
            best_metrics["accuracy"]
            - baseline_metrics["accuracy"]
        ),

        "total_elapsed_seconds": (
            time.perf_counter() - total_start
        ),

        "test_split_used": False,

        "source_checkpoints_preserved": True,

        "limitations": [
            "Medium Rain labels are synthetic.",
            "Development validation used for model selection.",
            "Confidence probabilities are not calibrated.",
        ],
    }

    write_json(
        output / "training_summary.json",
        summary,
    )

    print("\n" + "=" * 65)
    print(experiment_name, "SUMMARY")
    print("=" * 65)

    print("Completed epochs:", len(history))
    print("Best epoch:", best_payload["epoch"])

    print_metrics(best_metrics)

    print(
        "Macro-F1 improvement:",
        summary["macro_f1_improvement"],
    )

    print(
        "Conditional intensity accuracy:",
        best_metrics["conditional_intensity_accuracy"],
    )

    print("Checkpoint:", output / "best.pt")

    print("[PASS] Source files preserved.")
    print("[PASS] Frozen backbone unchanged.")
    print("No test images accessed.")


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--experiment",
        choices=("control", "hierarchical"),
        required=True,
    )

    parser.add_argument(
        "--execute-training",
        action="store_true",
    )

    parser.add_argument(
        "--device",
        choices=("cpu", "cuda"),
        default="cuda",
    )

    parser.add_argument(
        "--batch-size",
        type=int,
        default=4,
    )

    parser.add_argument(
        "--epochs",
        type=int,
        default=15,
    )

    parser.add_argument(
        "--learning-rate",
        type=float,
        default=1e-4,
    )

    parser.add_argument(
        "--patience",
        type=int,
        default=4,
    )

    parser.add_argument(
        "--seed",
        type=int,
        default=42,
    )

    args = parser.parse_args()

    if min(
        args.batch_size,
        args.epochs,
        args.patience,
    ) < 1:

        raise ValueError(
            "Invalid training configuration."
        )

    if not (
        math.isfinite(args.learning_rate)
        and args.learning_rate > 0
    ):

        raise ValueError("Invalid learning rate.")

    if not 0 <= args.seed < 2**32 - args.epochs:

        raise ValueError("Invalid seed.")

    if (
        args.device == "cuda"
        and not torch.cuda.is_available()
    ):

        raise RuntimeError("CUDA unavailable.")

    caches, report = load_verified_caches()

    print("[PASS] Fine-tuned caches verified.")

    print(
        "Training shape:",
        list(caches["train"]["features"].shape),
    )

    print(
        "Validation shape:",
        list(caches["validation"]["features"].shape),
    )

    if not args.execute_training:

        model, _ = load_finetuned_model("cpu")

        if backbone_fingerprint(model) != (
            report["metadata"]["backbone_sha256"]
        ):

            raise RuntimeError(
                "Backbone fingerprint mismatch."
            )

        print("[PASS] E5 readiness check.")
        print("No training performed.")

        return

    execute(
        args,
        caches,
        report,
    )


if __name__ == "__main__":

    main()
