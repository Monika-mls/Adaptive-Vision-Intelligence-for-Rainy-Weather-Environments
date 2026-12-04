
"""
Train the Phase II classifier using cached features.

E2-A: Cross-entropy control.
E2-B: Cross-entropy + ordinal-aware loss.

Original Phase I and E1 checkpoints remain unchanged.
"""

import argparse
import json
import math
import time

from pathlib import Path

import torch
import torch.nn as nn

from torch.utils.data import (
    DataLoader,
    TensorDataset,
)

from vision.severity_phase2.dataset import (
    CLASS_NAMES,
    CLASS_TO_INDEX,
    DEFAULT_MANIFEST,
)

from vision.severity_phase2.model import (
    DEFAULT_SOURCE_CHECKPOINT,
    create_four_class_model,
    sha256_file,
)

from vision.severity_phase2.cache_features import (
    verify_cache,
    backbone_fingerprint,
)

from vision.severity_phase2.metrics import (
    confusion_matrix,
    calculate_metrics,
)

from vision.severity_phase2.ordinal_metrics import (
    calculate_ordinal_metrics,
)

from vision.severity_phase2.ordinal_loss import (
    OrdinalSeverityLoss,
)

from vision.severity_phase2.train import (
    EarlyStopping,
    set_seed,
    atomic_save_checkpoint,
    write_json,
    save_history,
    print_metrics,
)


CACHE_DIR = Path(
    "outputs/severity_phase2/"
    "feature_cache/global_v1"
)

OUTPUT_ROOT = Path(
    "checkpoints/severity_phase2"
)

EXPERIMENTS = {

    "control": {
        "name": "E2-A",
        "ordinal_weight": 0.0,
        "directory": "cached_control_run_01",
    },

    "ordinal": {
        "name": "E2-B",
        "ordinal_weight": 0.5,
        "directory": "cached_ordinal_run_01",
    },
}

EXPECTED_COUNTS = {

    "train": [774, 782, 762, 782],

    "validation": [110, 110, 110, 110],
}


def load_caches(cache_dir=CACHE_DIR):

    cache_dir = Path(cache_dir)

    report_path = cache_dir / "cache_report.json"

    report = json.loads(
        report_path.read_text(
            encoding="utf-8"
        )
    )

    if report["status"] != "cache_verified":

        raise RuntimeError(
            "Feature cache has not passed verification."
        )

    metadata = report["metadata"]

    expected_metadata = {

        "architecture": "mobilenet_v3_small",

        "preprocessing": "IMAGENET1K_V1",

        "feature_dim": 576,

        "classes": list(CLASS_NAMES),

        "class_to_index": CLASS_TO_INDEX,

        "manifest_sha256":
            sha256_file(DEFAULT_MANIFEST),

        "source_checkpoint_sha256":
            sha256_file(DEFAULT_SOURCE_CHECKPOINT),
    }

    for key, expected in expected_metadata.items():

        if metadata.get(key) != expected:

            raise RuntimeError(
                f"Cache metadata mismatch: {key}"
            )

    caches = {}

    for split in ("train", "validation"):

        path = cache_dir / f"{split}.pt"

        expected_hash = (
            report["splits"][split]["cache_sha256"]
        )

        if sha256_file(path) != expected_hash:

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

        row["scene_group_id"]

        for row in caches["train"]["samples"]
    }

    val_groups = {

        row["scene_group_id"]

        for row in caches["validation"]["samples"]
    }

    if train_groups & val_groups:

        raise RuntimeError(
            "Cross-split scene leakage detected."
        )

    return caches, report


def create_cached_loader(
    payload,
    batch_size=4,
    shuffle=False,
    seed=42,
):

    if batch_size < 1:

        raise ValueError(
            "Batch size must be positive."
        )

    # Reloaded features are ordinary CPU tensors.
    # They do not require gradients.

    features = payload["features"].detach().clone()

    labels = payload["labels"].detach().clone()

    dataset = TensorDataset(
        features,
        labels,
    )

    generator = torch.Generator()

    generator.manual_seed(seed)

    return DataLoader(

        dataset,

        batch_size=batch_size,

        shuffle=shuffle,

        num_workers=0,

        pin_memory=False,

        generator=generator,
    )


def run_cached_epoch(
    model,
    loader,
    criterion,
    device,
    optimizer=None,
):

    training = optimizer is not None

    model.train(training)

    if model.model.features.training:

        raise RuntimeError(
            "Frozen backbone entered training mode."
        )

    matrix = torch.zeros(
        (4, 4),
        dtype=torch.long,
    )

    total_loss = 0.0

    total_ce = 0.0

    total_ordinal = 0.0

    total_images = 0

    start = time.perf_counter()

    with torch.set_grad_enabled(training):

        for features, labels in loader:

            features = features.to(device)

            labels = labels.to(device)

            if training:

                optimizer.zero_grad(
                    set_to_none=True
                )

            # Direct classifier execution.
            # No image decoding or backbone computation.

            logits = model.model.classifier(
                features
            )

            losses = criterion.components(
                logits,
                labels,
            )

            loss = losses["total_loss"]

            if not torch.isfinite(loss).item():

                raise RuntimeError(
                    "Non-finite training loss."
                )

            if training:

                loss.backward()

                optimizer.step()

            count = len(labels)

            total_images += count

            total_loss += (
                loss.detach().item() * count
            )

            total_ce += (

                losses["cross_entropy"]
                .detach().item() * count
            )

            total_ordinal += (

                losses["ordinal_penalty"]
                .detach().item() * count
            )

            matrix += confusion_matrix(

                logits.detach(),

                labels.detach(),
            )

    if total_images == 0:

        raise RuntimeError(
            "Empty training or validation split."
        )

    if device.type == "cuda":

        torch.cuda.synchronize()

    elapsed = time.perf_counter() - start

    return {

        "loss":
            total_loss / total_images,

        "cross_entropy":
            total_ce / total_images,

        "ordinal_penalty":
            total_ordinal / total_images,

        "elapsed_seconds":
            elapsed,

        "images_per_second": (
            total_images / elapsed
            if elapsed > 0 else None
        ),

        **calculate_metrics(matrix),

        **calculate_ordinal_metrics(matrix),
    }


def print_ordinal_metrics(metrics):

    print(
        "\nSeverity-specific metrics:"
    )

    print(

        "Mean absolute severity error:",

        round(
            metrics["mean_absolute_severity_error"],
            4,
        ),
    )

    print(

        "Severe misclassification rate:",

        f"{metrics['severe_misclassification_rate'] * 100:.2f}%",
    )

    print(

        "Heavy Rain underestimation:",

        f"{metrics['heavy_underestimation_rate'] * 100:.2f}%",
    )

    print(

        "Heavy to Light/No Rain:",

        metrics["heavy_to_light_or_clean_count"],
    )

    print(

        "Rainy to No Rain:",

        metrics["rainy_to_clean_count"],
    )


def make_best_checkpoint(
    model,
    epoch,
    metrics,
    settings,
    cache_report,
):

    return {

        "epoch": epoch,

        "model_state_dict": {

            key: value.detach().cpu().clone()

            for key, value
            in model.state_dict().items()
        },

        "classes": list(CLASS_NAMES),

        "class_to_index": CLASS_TO_INDEX,

        "architecture": "mobilenet_v3_small",

        "preprocessing": "IMAGENET1K_V1",

        "experiment_type":
            "phase2_cached_classifier",

        "backbone_frozen": True,

        "best_macro_f1":
            metrics["macro_f1"],

        "manifest_sha256":
            cache_report["metadata"]["manifest_sha256"],

        "source_checkpoint_sha256":
            cache_report["metadata"]["source_checkpoint_sha256"],

        "backbone_sha256":
            cache_report["metadata"]["backbone_sha256"],

        "config": settings,

        "validation_metrics": metrics,
    }


def execute_training(args, caches, cache_report):

    experiment = EXPERIMENTS[args.experiment]

    output = (
        OUTPUT_ROOT / experiment["directory"]
    )

    if output.exists():

        raise FileExistsError(

            f"Run directory already exists: {output}. "

            "Preserve the previous experiment."
        )

    device = torch.device(args.device)

    set_seed(args.seed)

    model = create_four_class_model(

        source_checkpoint=DEFAULT_SOURCE_CHECKPOINT,

        device=device,
    )

    original_source_hash = sha256_file(
        DEFAULT_SOURCE_CHECKPOINT
    )

    original_backbone_hash = backbone_fingerprint(
        model
    )

    if original_backbone_hash != (
        cache_report["metadata"]["backbone_sha256"]
    ):

        raise RuntimeError(
            "Model backbone differs from cached backbone."
        )

    if any(

        parameter.requires_grad

        for parameter
        in model.model.features.parameters()
    ):

        raise RuntimeError(
            "Backbone is not frozen."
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

    optimizer = torch.optim.AdamW(

        model.model.classifier.parameters(),

        lr=args.learning_rate,

        weight_decay=1e-4,
    )

    criterion = OrdinalSeverityLoss(

        ordinal_weight=experiment["ordinal_weight"]
    )

    stopper = EarlyStopping(

        patience=args.patience,

        min_delta=1e-4,
    )

    settings = {

        "experiment": experiment["name"],

        "ordinal_weight":
            experiment["ordinal_weight"],

        "epochs": args.epochs,

        "batch_size": args.batch_size,

        "learning_rate": args.learning_rate,

        "weight_decay": 1e-4,

        "patience": args.patience,

        "min_delta": 1e-4,

        "seed": args.seed,

        "device": args.device,

        "feature_dim": 576,

        "classes": list(CLASS_NAMES),

        "cache_metadata":
            cache_report["metadata"],

        "cache_hashes": {

            split:
                info["cache_sha256"]

            for split, info
            in cache_report["splits"].items()
        },
    }

    output.mkdir(
        parents=True,
        exist_ok=False,
    )

    write_json(
        output / "config.json",
        settings,
    )

    print("=" * 65)

    print(
        f"EXPERIMENT {experiment['name']} "
        "- CACHED CLASSIFIER TRAINING"
    )

    print("=" * 65)

    print("Device:", device)

    print(
        "Ordinal weight:",
        experiment["ordinal_weight"],
    )

    print(
        "Training samples:",
        len(train_loader.dataset),
    )

    print(
        "Validation samples:",
        len(val_loader.dataset),
    )

    print("Output directory:", output)

    history = []

    best_record = None

    best_payload = None

    stop_reason = "maximum_epochs_reached"

    total_start = time.perf_counter()

    try:

        for epoch in range(1, args.epochs + 1):

            set_seed(args.seed + epoch)

            train_loader.generator.manual_seed(
                args.seed + epoch
            )

            val_loader.generator.manual_seed(
                args.seed + epoch
            )

            if device.type == "cuda":

                torch.cuda.reset_peak_memory_stats()

            training = run_cached_epoch(

                model=model,

                loader=train_loader,

                criterion=criterion,

                device=device,

                optimizer=optimizer,
            )

            validation = run_cached_epoch(

                model=model,

                loader=val_loader,

                criterion=criterion,

                device=device,
            )

            if backbone_fingerprint(model) != (
                original_backbone_hash
            ):

                raise RuntimeError(
                    "Frozen backbone changed."
                )

            improved, should_stop = stopper.step(

                validation["macro_f1"],

                epoch,
            )

            peak_allocated = None

            if device.type == "cuda":

                peak_allocated = (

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

                "peak_gpu_allocated_mib":
                    peak_allocated,
            }

            history.append(record)

            if improved:

                best_record = record

                best_payload = make_best_checkpoint(

                    model,

                    epoch,

                    validation,

                    settings,

                    cache_report,
                )

            # Save the completed epoch state first.

            last_payload = {

                "epoch": epoch,

                "model_state_dict":
                    model.state_dict(),

                "optimizer_state_dict":
                    optimizer.state_dict(),

                "early_stopping":
                    stopper.state_dict(),

                "history": history,

                "config": settings,

                "best_checkpoint": best_payload,
            }

            atomic_save_checkpoint(

                output / "last.pt",

                last_payload,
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

            print("\n" + "=" * 65)

            print(
                f"EPOCH {epoch}/{args.epochs}"
            )

            print("=" * 65)

            print(

                f"Training loss: "
                f"{training['loss']:.4f}"
            )

            print(

                f"Training accuracy: "
                f"{training['accuracy'] * 100:.2f}%"
            )

            print(

                f"Validation loss: "
                f"{validation['loss']:.4f}"
            )

            print(

                f"Validation cross-entropy: "
                f"{validation['cross_entropy']:.4f}"
            )

            print(

                f"Validation ordinal penalty: "
                f"{validation['ordinal_penalty']:.4f}"
            )

            print_metrics(validation)

            print_ordinal_metrics(validation)

            print(

                f"Training seconds: "
                f"{training['elapsed_seconds']:.2f}"
            )

            print(

                f"Validation seconds: "
                f"{validation['elapsed_seconds']:.2f}"
            )

            print(

                "Peak allocated VRAM MiB:",

                peak_allocated,
            )

            print(

                "Best epoch:",

                stopper.best_epoch,
            )

            print(

                f"Early stopping counter: "
                f"{stopper.counter}/{args.patience}"
            )

            print(
                "[PASS] Frozen backbone unchanged."
            )

            if should_stop:

                stop_reason = "early_stopping"

                break

    except KeyboardInterrupt:

        stop_reason = "interrupted"

        print(
            "\nTraining interrupted."
        )

    if sha256_file(DEFAULT_SOURCE_CHECKPOINT) != (
        original_source_hash
    ):

        raise RuntimeError(
            "Original Phase I checkpoint changed."
        )

    # Recover only fully saved epoch data.

    last_path = output / "last.pt"

    if not last_path.is_file():

        print(
            "No complete epoch was saved."
        )

        return

    completed = torch.load(

        last_path,

        map_location="cpu",

        weights_only=True,
    )

    history = completed["history"]

    best_payload = completed["best_checkpoint"]

    best_epoch = best_payload["epoch"]

    best_record = next(

        row for row in history

        if row["epoch"] == best_epoch
    )

    atomic_save_checkpoint(

        output / "best.pt",

        best_payload,
    )

    save_history(
        output,
        history,
    )

    total_elapsed = (
        time.perf_counter() - total_start
    )

    summary = {

        "status": stop_reason,

        "experiment": experiment["name"],

        "ordinal_weight":
            experiment["ordinal_weight"],

        "completed_epochs": len(history),

        "best_epoch": best_epoch,

        "best_validation_accuracy":
            best_record["validation"]["accuracy"],

        "best_validation_macro_f1":
            best_record["validation"]["macro_f1"],

        "best_validation_metrics":
            best_record["validation"],

        "total_elapsed_seconds":
            total_elapsed,

        "total_training_loop_seconds": sum(

            row["training"]["elapsed_seconds"]

            for row in history
        ),

        "total_validation_loop_seconds": sum(

            row["validation"]["elapsed_seconds"]

            for row in history
        ),

        "source_checkpoint_preserved": True,

        "test_split_used": False,

        "limitations": [

            "Backbone remains frozen.",

            "Medium Rain labels are synthetic.",

            "Validation data is used for model selection.",

            "Confidence has not been calibrated.",
        ],
    }

    write_json(

        output / "training_summary.json",

        summary,
    )

    print("\n" + "=" * 65)

    print("CACHED TRAINING SUMMARY")

    print("=" * 65)

    print("Experiment:", experiment["name"])

    print("Stop reason:", stop_reason)

    print("Completed epochs:", len(history))

    print("Best epoch:", best_epoch)

    print_metrics(
        best_record["validation"]
    )

    print_ordinal_metrics(
        best_record["validation"]
    )

    print(

        "\nTotal elapsed seconds:",

        round(total_elapsed, 2),
    )

    print(
        "Checkpoint:",
        output / "best.pt",
    )

    print(
        "[PASS] Original checkpoint preserved."
    )

    print("Test split not accessed.")


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(

        "--experiment",

        choices=("control", "ordinal"),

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

        "--epochs",

        type=int,

        default=15,
    )

    parser.add_argument(

        "--batch-size",

        type=int,

        default=4,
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

    if args.epochs < 1:

        raise ValueError("Invalid epoch count.")

    if args.batch_size < 1:

        raise ValueError("Invalid batch size.")

    if args.patience < 1:

        raise ValueError("Invalid patience.")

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

    caches, cache_report = load_caches()

    experiment = EXPERIMENTS[args.experiment]

    print(
        "[PASS] Feature cache verification."
    )

    print("Experiment:", experiment["name"])

    print(
        "Ordinal weight:",
        experiment["ordinal_weight"],
    )

    print(

        "Training shape:",

        list(caches["train"]["features"].shape),
    )

    print(

        "Validation shape:",

        list(caches["validation"]["features"].shape),
    )

    if not args.execute_training:

        print(
            "[PASS] Cached training readiness check."
        )

        print("No training performed.")

        return

    execute_training(

        args,

        caches,

        cache_report,
    )


if __name__ == "__main__":

    main()
