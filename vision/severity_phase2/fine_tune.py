
"""Selective backbone fine-tuning for Phase II - Experiment E3."""

import argparse
import json
import math
import time

from pathlib import Path

import torch
import torch.nn as nn

from vision.severity_phase2.dataset import (
    CLASS_NAMES,
    CLASS_TO_INDEX,
    DEFAULT_MANIFEST,
    DEFAULT_DATA_ROOT,
    create_four_class_dataloader,
)

from vision.severity_phase2.model import (
    DEFAULT_SOURCE_CHECKPOINT,
    create_four_class_model,
    parameter_summary,
    sha256_file,
)

from vision.severity_phase2.metrics import (
    confusion_matrix,
    calculate_metrics,
)

from vision.severity_phase2.ordinal_metrics import (
    calculate_ordinal_metrics,
)

from vision.severity_phase2.train import (
    EarlyStopping,
    set_seed,
    atomic_save_checkpoint,
    write_json,
    save_history,
    print_metrics,
)


SOURCE_CHECKPOINT = Path(
    "checkpoints/severity_phase2/"
    "cached_control_run_01/best.pt"
)

OUTPUT_DIR = Path(
    "checkpoints/severity_phase2/"
    "finetune_run_01"
)


def load_source_model(device):

    checkpoint = torch.load(
        SOURCE_CHECKPOINT,
        map_location="cpu",
        weights_only=True,
    )

    expected = {
        "architecture": "mobilenet_v3_small",
        "preprocessing": "IMAGENET1K_V1",
        "class_to_index": CLASS_TO_INDEX,
        "manifest_sha256": sha256_file(DEFAULT_MANIFEST),
        "source_checkpoint_sha256": sha256_file(
            DEFAULT_SOURCE_CHECKPOINT
        ),
        "experiment_type": "phase2_cached_classifier",
    }

    for key, value in expected.items():

        if checkpoint.get(key) != value:
            raise ValueError(
                f"Source checkpoint mismatch: {key}"
            )

    if tuple(checkpoint["classes"]) != CLASS_NAMES:
        raise ValueError("Class order mismatch.")

    if checkpoint["config"]["ordinal_weight"] != 0.0:
        raise ValueError(
            "Expected E2-A control checkpoint."
        )

    model = create_four_class_model(device="cpu")

    model.load_state_dict(
        checkpoint["model_state_dict"],
        strict=True,
    )

    return model.to(device), checkpoint


def configure_fine_tuning(model, last_blocks=2):

    blocks = list(model.model.features.children())

    if not 1 <= last_blocks < len(blocks):
        raise ValueError(
            "Invalid number of unfrozen blocks."
        )

    # Freeze all backbone parameters first.

    for parameter in model.model.features.parameters():
        parameter.requires_grad_(False)

    # Unfreeze only the selected final blocks.

    for block in blocks[-last_blocks:]:

        for parameter in block.parameters():
            parameter.requires_grad_(True)

    # Keep BatchNorm affine parameters frozen.

    for module in model.model.features.modules():

        if isinstance(
            module,
            nn.modules.batchnorm._BatchNorm,
        ):

            module.eval()

            for parameter in module.parameters():
                parameter.requires_grad_(False)

    # Train the classifier.

    for parameter in model.model.classifier.parameters():
        parameter.requires_grad_(True)

    # Disable the wrapper's fully frozen-backbone mode.

    model.backbone_frozen = False

    return list(
        range(len(blocks) - last_blocks, len(blocks))
    )


def set_training_mode(model, training):

    model.train(training)

    # Keep feature extractor BatchNorm statistics fixed.

    for module in model.model.features.modules():

        if isinstance(
            module,
            nn.modules.batchnorm._BatchNorm,
        ):
            module.eval()

    return model


def create_optimizer(
    model,
    backbone_lr=1e-5,
    classifier_lr=5e-5,
):

    for lr in (backbone_lr, classifier_lr):

        if not math.isfinite(lr) or lr <= 0:
            raise ValueError("Invalid learning rate.")

    backbone_parameters = [

        parameter

        for parameter in model.model.features.parameters()

        if parameter.requires_grad
    ]

    classifier_parameters = [

        parameter

        for parameter in model.model.classifier.parameters()

        if parameter.requires_grad
    ]

    if not backbone_parameters:
        raise RuntimeError(
            "No trainable backbone parameters."
        )

    if not classifier_parameters:
        raise RuntimeError(
            "No trainable classifier parameters."
        )

    return torch.optim.AdamW(
        [
            {
                "params": backbone_parameters,
                "lr": backbone_lr,
            },
            {
                "params": classifier_parameters,
                "lr": classifier_lr,
            },
        ],
        weight_decay=1e-4,
    )


def snapshot_protected_state(model):

    protected = {}

    for name, parameter in (
        model.model.features.named_parameters()
    ):

        if not parameter.requires_grad:

            protected[f"parameter:{name}"] = (
                parameter.detach().cpu().clone()
            )

    for name, buffer in (
        model.model.features.named_buffers()
    ):

        protected[f"buffer:{name}"] = (
            buffer.detach().cpu().clone()
        )

    return protected


def verify_protected_state(model, original):

    current = snapshot_protected_state(model)

    if set(current) != set(original):
        raise RuntimeError(
            "Protected parameter structure changed."
        )

    for name, value in current.items():

        if not torch.equal(value, original[name]):
            raise RuntimeError(
                f"Protected state changed: {name}"
            )


def snapshot_trainable_backbone(model):

    return {

        name: parameter.detach().cpu().clone()

        for name, parameter in (
            model.model.features.named_parameters()
        )

        if parameter.requires_grad
    }


def backbone_has_changed(model, original):

    current = snapshot_trainable_backbone(model)

    if set(current) != set(original):
        raise RuntimeError(
            "Trainable backbone structure changed."
        )

    return any(

        not torch.equal(current[name], value)

        for name, value in original.items()
    )


def run_epoch(
    model,
    loader,
    device,
    optimizer=None,
    epoch=0,
    log_every=50,
):

    training = optimizer is not None

    set_training_mode(model, training)

    criterion = nn.CrossEntropyLoss()

    matrix = torch.zeros(
        (4, 4),
        dtype=torch.long,
    )

    total_loss = 0.0
    total_images = 0

    start = time.perf_counter()

    with torch.set_grad_enabled(training):

        for index, (images, labels) in enumerate(
            loader,
            start=1,
        ):

            images = images.to(device)
            labels = labels.to(device)

            if training:
                optimizer.zero_grad(set_to_none=True)

            logits = model(images)

            if logits.shape != (len(labels), 4):
                raise RuntimeError(
                    "Unexpected output shape."
                )

            loss = criterion(logits, labels)

            if not torch.isfinite(loss).item():
                raise RuntimeError("Non-finite loss.")

            if training:

                loss.backward()

                # Protect against invalid gradients.

                gradient_norm = (
                    torch.nn.utils.clip_grad_norm_(
                        [
                            parameter
                            for parameter in model.parameters()
                            if parameter.requires_grad
                        ],
                        max_norm=5.0,
                        error_if_nonfinite=True,
                    )
                )

                optimizer.step()

            count = len(labels)

            total_loss += loss.detach().item() * count
            total_images += count

            matrix += confusion_matrix(
                logits.detach(),
                labels.detach(),
            )

            if index % log_every == 0 or index == len(loader):

                stage = (
                    "TRAIN" if training else "VALIDATION"
                )

                print(
                    f"Epoch {epoch:02d} | "
                    f"{stage:<10} | "
                    f"Batch {index}/{len(loader)} | "
                    f"Loss: {total_loss / total_images:.4f}",
                    flush=True,
                )

    if total_images == 0:
        raise RuntimeError("Empty dataset split.")

    if device.type == "cuda":
        torch.cuda.synchronize()

    elapsed = time.perf_counter() - start

    return {
        "loss": total_loss / total_images,
        "elapsed_seconds": elapsed,
        "images_per_second": (
            total_images / elapsed
            if elapsed > 0 else None
        ),
        **calculate_metrics(matrix),
        **calculate_ordinal_metrics(matrix),
    }


def make_checkpoint(
    model,
    epoch,
    metrics,
    settings,
):

    return {
        "epoch": epoch,

        "model_state_dict": {
            name: value.detach().cpu().clone()
            for name, value in model.state_dict().items()
        },

        "architecture": "mobilenet_v3_small",
        "preprocessing": "IMAGENET1K_V1",
        "classes": list(CLASS_NAMES),
        "class_to_index": CLASS_TO_INDEX,

        "experiment_type": "phase2_selective_finetuning",
        "backbone_frozen": False,

        "best_macro_f1": metrics["macro_f1"],

        "manifest_sha256":
            settings["manifest_sha256"],

        "source_checkpoint_sha256":
            settings["phase1_checkpoint_sha256"],

        "parent_checkpoint_sha256":
            settings["parent_checkpoint_sha256"],

        "validation_metrics": metrics,
        "config": settings,
    }


def create_loaders(batch_size, seed):

    train_loader = create_four_class_dataloader(
        manifest_path=DEFAULT_MANIFEST,
        data_root=DEFAULT_DATA_ROOT,
        split="train",
        batch_size=batch_size,
        shuffle=True,
        seed=seed,
    )

    val_loader = create_four_class_dataloader(
        manifest_path=DEFAULT_MANIFEST,
        data_root=DEFAULT_DATA_ROOT,
        split="validation",
        batch_size=batch_size,
        shuffle=False,
        seed=seed,
    )

    return train_loader, val_loader


def run_preflight(model, loader, optimizer, device):

    print("\nFINE-TUNING PREFLIGHT")

    protected = snapshot_protected_state(model)

    original = snapshot_trainable_backbone(model)

    # Retain temporary state so that this check
    # does not influence a subsequent experiment.

    saved_model = {
        name: value.detach().cpu().clone()
        for name, value in model.state_dict().items()
    }

    images, labels = next(iter(loader))

    images = images.to(device)
    labels = labels.to(device)

    set_training_mode(model, True)

    optimizer.zero_grad(set_to_none=True)

    logits = model(images)

    loss = nn.CrossEntropyLoss()(logits, labels)

    if not torch.isfinite(loss).item():
        raise RuntimeError("Invalid preflight loss.")

    loss.backward()

    backbone_gradients = [

        parameter.grad

        for parameter in model.model.features.parameters()

        if parameter.requires_grad
        and parameter.grad is not None
    ]

    if not backbone_gradients:
        raise RuntimeError(
            "No gradients reached the unfrozen backbone."
        )

    if not all(
        torch.isfinite(gradient).all().item()
        for gradient in backbone_gradients
    ):
        raise RuntimeError("Invalid backbone gradients.")

    norm = sum(
        gradient.detach().square().sum().item()
        for gradient in backbone_gradients
    ) ** 0.5

    if norm <= 0:
        raise RuntimeError("Zero backbone gradient norm.")

    optimizer.step()

    verify_protected_state(model, protected)

    if not backbone_has_changed(model, original):
        raise RuntimeError(
            "Trainable backbone did not update."
        )

    print("Input shape:", list(images.shape))
    print("Output shape:", list(logits.shape))
    print("Temporary loss:", loss.item())
    print("Backbone gradient norm:", norm)

    print("[PASS] Unfrozen backbone received gradients.")
    print("[PASS] Selected backbone parameters updated.")
    print("[PASS] Protected parameters unchanged.")
    print("[PASS] BatchNorm buffers unchanged.")

    if device.type == "cuda":

        torch.cuda.synchronize()

        print(
            "Peak allocated GPU memory MiB:",
            torch.cuda.max_memory_allocated() / 1024**2,
        )

        print(
            "Peak reserved GPU memory MiB:",
            torch.cuda.max_memory_reserved() / 1024**2,
        )

    model.load_state_dict(saved_model, strict=True)

    print("[PASS] Temporary model changes reverted.")
    print("No persistent checkpoints saved.")


def execute_training(
    args,
    model,
    source,
    train_loader,
    val_loader,
    device,
    unfrozen_indices,
):

    if OUTPUT_DIR.exists():
        raise FileExistsError(
            f"Experiment directory exists: {OUTPUT_DIR}"
        )

    optimizer = create_optimizer(
        model,
        args.backbone_lr,
        args.classifier_lr,
    )

    phase1_hash = sha256_file(DEFAULT_SOURCE_CHECKPOINT)

    parent_hash = sha256_file(SOURCE_CHECKPOINT)

    manifest_hash = sha256_file(DEFAULT_MANIFEST)

    settings = {
        "experiment": "E3",
        "epochs": args.epochs,
        "batch_size": args.batch_size,
        "last_blocks": args.last_blocks,
        "unfrozen_block_indices": unfrozen_indices,
        "backbone_lr": args.backbone_lr,
        "classifier_lr": args.classifier_lr,
        "weight_decay": 1e-4,
        "patience": args.patience,
        "min_delta": 1e-4,
        "gradient_clip_norm": 5.0,
        "seed": args.seed,
        "device": str(device),
        "batchnorm_frozen": True,
        "manifest_sha256": manifest_hash,
        "phase1_checkpoint_sha256": phase1_hash,
        "parent_checkpoint_sha256": parent_hash,
        "parent_epoch": source["epoch"],
        "parameters": parameter_summary(model),
    }

    print("\nEVALUATING STARTING CHECKPOINT")

    starting_metrics = run_epoch(
        model,
        val_loader,
        device,
        epoch=0,
    )

    print_metrics(starting_metrics)

    expected_f1 = source["best_macro_f1"]

    # Check for unexpected differences before training.

    if abs(
        starting_metrics["macro_f1"] - expected_f1
    ) > 0.005:

        raise RuntimeError(
            "Starting checkpoint performance differs "
            "from the recorded E2-A result."
        )

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=False,
    )

    write_json(
        OUTPUT_DIR / "config.json",
        settings,
    )

    write_json(
        OUTPUT_DIR / "starting_metrics.json",
        starting_metrics,
    )

    protected = snapshot_protected_state(model)

    initial_trainable = snapshot_trainable_backbone(model)

    stopper = EarlyStopping(
        patience=args.patience,
        min_delta=1e-4,
    )

    # Epoch zero is the original trained E2-A model.
    # Do not select a worse model merely because it
    # has undergone additional training.

    stopper.step(
        starting_metrics["macro_f1"],
        0,
    )

    best_metrics = starting_metrics

    best_payload = make_checkpoint(
        model,
        0,
        starting_metrics,
        settings,
    )

    atomic_save_checkpoint(
        OUTPUT_DIR / "best.pt",
        best_payload,
    )

    history = []

    stop_reason = "maximum_epochs_reached"

    total_start = time.perf_counter()

    try:

        for epoch in range(1, args.epochs + 1):

            epoch_seed = args.seed + epoch

            set_seed(epoch_seed)

            train_loader.generator.manual_seed(epoch_seed)
            val_loader.generator.manual_seed(epoch_seed)

            if device.type == "cuda":
                torch.cuda.reset_peak_memory_stats()

            print(
                f"\nSTARTING E3 EPOCH {epoch}/{args.epochs}",
                flush=True,
            )

            training = run_epoch(
                model,
                train_loader,
                device,
                optimizer=optimizer,
                epoch=epoch,
                log_every=args.log_every,
            )

            validation = run_epoch(
                model,
                val_loader,
                device,
                epoch=epoch,
                log_every=args.log_every,
            )

            verify_protected_state(
                model,
                protected,
            )

            if not backbone_has_changed(
                model,
                initial_trainable,
            ):
                raise RuntimeError(
                    "Unfrozen backbone has not changed."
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
                "early_stopping_counter": stopper.counter,
                "peak_gpu_allocated_mib": peak_allocated,
            }

            history.append(record)

            if improved:

                best_metrics = validation

                best_payload = make_checkpoint(
                    model,
                    epoch,
                    validation,
                    settings,
                )

            last_payload = {
                "epoch": epoch,
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "early_stopping": stopper.state_dict(),
                "history": history,
                "config": settings,
                "best_checkpoint": best_payload,
                "best_metrics": best_metrics,
            }

            atomic_save_checkpoint(
                OUTPUT_DIR / "last.pt",
                last_payload,
            )

            if improved:

                atomic_save_checkpoint(
                    OUTPUT_DIR / "best.pt",
                    best_payload,
                )

            save_history(OUTPUT_DIR, history)

            print("\nEPOCH", epoch, "COMPLETE")

            print(
                f"Train accuracy: "
                f"{training['accuracy'] * 100:.2f}%"
            )

            print(
                f"Train loss: {training['loss']:.4f}"
            )

            print(
                f"Validation loss: "
                f"{validation['loss']:.4f}"
            )

            print_metrics(validation)

            print(
                "Mean absolute severity error:",
                validation["mean_absolute_severity_error"],
            )

            print(
                "Heavy underestimation:",
                validation["heavy_underestimation_rate"],
            )

            print(
                "Rainy to No Rain:",
                validation["rainy_to_clean_count"],
            )

            print(
                "Peak GPU allocated MiB:",
                peak_allocated,
            )

            print(
                "Best epoch:",
                stopper.best_epoch,
            )

            print(
                f"Early stopping: "
                f"{stopper.counter}/{args.patience}"
            )

            print("[PASS] Protected parameters unchanged.")
            print("[PASS] Trainable backbone updated.")

            if should_stop:

                stop_reason = "early_stopping"

                print("Early stopping triggered.")

                break

    except KeyboardInterrupt:

        stop_reason = "interrupted"

        print("\nTraining interrupted.")

    finally:

        for path, original_hash in (
            (DEFAULT_SOURCE_CHECKPOINT, phase1_hash),
            (SOURCE_CHECKPOINT, parent_hash),
            (DEFAULT_MANIFEST, manifest_hash),
        ):

            if sha256_file(path) != original_hash:
                raise RuntimeError(
                    f"Protected file changed: {path}"
                )

        print("[PASS] Original files preserved.")

    # Recover only the latest fully saved epoch.

    last_path = OUTPUT_DIR / "last.pt"

    if last_path.exists():

        completed = torch.load(
            last_path,
            map_location="cpu",
            weights_only=True,
        )

        history = completed["history"]

        best_payload = completed["best_checkpoint"]

        best_metrics = completed["best_metrics"]

    else:

        history = []

        best_payload = torch.load(
            OUTPUT_DIR / "best.pt",
            map_location="cpu",
            weights_only=True,
        )

        best_metrics = starting_metrics

    atomic_save_checkpoint(
        OUTPUT_DIR / "best.pt",
        best_payload,
    )

    save_history(OUTPUT_DIR, history)

    summary = {
        "experiment": "E3",
        "status": stop_reason,
        "completed_epochs": len(history),
        "best_epoch": best_payload["epoch"],
        "starting_metrics": starting_metrics,
        "best_validation_metrics": best_metrics,
        "best_validation_accuracy": best_metrics["accuracy"],
        "best_validation_macro_f1": best_metrics["macro_f1"],
        "macro_f1_improvement": (
            best_metrics["macro_f1"]
            - starting_metrics["macro_f1"]
        ),
        "accuracy_improvement": (
            best_metrics["accuracy"]
            - starting_metrics["accuracy"]
        ),
        "fine_tuned_checkpoint_selected": (
            best_payload["epoch"] > 0
        ),
        "total_elapsed_seconds": (
            time.perf_counter() - total_start
        ),
        "test_split_used": False,
        "limitations": [
            "Synthetic Medium Rain labels.",
            "Validation used for model selection.",
            "Natural Medium Rain generalization unknown.",
            "Confidence calibration pending.",
        ],
    }

    write_json(
        OUTPUT_DIR / "training_summary.json",
        summary,
    )

    print("\nE3 TRAINING SUMMARY")

    print("Stop reason:", stop_reason)
    print("Completed epochs:", len(history))
    print("Best epoch:", best_payload["epoch"])

    print_metrics(best_metrics)

    print(
        "Macro-F1 improvement:",
        summary["macro_f1_improvement"],
    )

    print(
        "Fine-tuned checkpoint selected:",
        summary["fine_tuned_checkpoint_selected"],
    )

    print("Checkpoint:", OUTPUT_DIR / "best.pt")
    print("Test split not accessed.")


def main():

    parser = argparse.ArgumentParser()

    mode = parser.add_mutually_exclusive_group()

    mode.add_argument(
        "--preflight",
        action="store_true",
    )

    mode.add_argument(
        "--execute-training",
        action="store_true",
    )

    parser.add_argument(
        "--device",
        choices=("cuda", "cpu"),
        default="cuda",
    )

    parser.add_argument(
        "--last-blocks",
        type=int,
        default=2,
    )

    parser.add_argument(
        "--epochs",
        type=int,
        default=8,
    )

    parser.add_argument(
        "--batch-size",
        type=int,
        default=4,
    )

    parser.add_argument(
        "--backbone-lr",
        type=float,
        default=1e-5,
    )

    parser.add_argument(
        "--classifier-lr",
        type=float,
        default=5e-5,
    )

    parser.add_argument(
        "--patience",
        type=int,
        default=3,
    )

    parser.add_argument(
        "--seed",
        type=int,
        default=42,
    )

    parser.add_argument(
        "--log-every",
        type=int,
        default=50,
    )

    args = parser.parse_args()

    if min(
        args.epochs,
        args.batch_size,
        args.patience,
        args.log_every,
    ) < 1:
        raise ValueError("Invalid training configuration.")

    if not 0 <= args.seed < 2**32 - args.epochs:
        raise ValueError("Invalid random seed.")

    device = torch.device(args.device)

    if device.type == "cuda":

        if not torch.cuda.is_available():
            raise RuntimeError("CUDA unavailable.")

        torch.cuda.reset_peak_memory_stats()

    set_seed(args.seed)

    model, source = load_source_model(device)

    indices = configure_fine_tuning(
        model,
        args.last_blocks,
    )

    train_loader, val_loader = create_loaders(
        args.batch_size,
        args.seed,
    )

    print("=" * 65)
    print("PHASE II - SELECTIVE FINE-TUNING")
    print("=" * 65)

    print("Source checkpoint:", SOURCE_CHECKPOINT)
    print("Source epoch:", source["epoch"])
    print("Source Macro-F1:", source["best_macro_f1"])
    print("Unfrozen block indices:", indices)
    print("Device:", device)

    print(
        json.dumps(
            parameter_summary(model),
            indent=2,
        )
    )

    if args.preflight:

        optimizer = create_optimizer(
            model,
            args.backbone_lr,
            args.classifier_lr,
        )

        run_preflight(
            model,
            train_loader,
            optimizer,
            device,
        )

    elif args.execute_training:

        execute_training(
            args,
            model,
            source,
            train_loader,
            val_loader,
            device,
            indices,
        )

    else:

        print("[PASS] Fine-tuning readiness check.")
        print("No training performed.")


if __name__ == "__main__":
    main()
