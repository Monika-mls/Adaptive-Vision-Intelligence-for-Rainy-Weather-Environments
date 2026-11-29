
"""
Four-class rain severity classifier training.

Adaptive Vision Intelligence - Phase II

Default execution:
    Read-only training readiness check.

Training:
    --execute-training

Resume:
    --execute-training --resume

No original Phase I checkpoints are overwritten.
"""

import argparse
import csv
import hashlib
import json
import math
import os
import random
import tempfile
import time

from dataclasses import dataclass, asdict
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

from vision.severity_phase2.dataset import (
    CLASS_NAMES,
    CLASS_TO_INDEX,
    NUM_CLASSES,
    DEFAULT_MANIFEST,
    DEFAULT_DATA_ROOT,
    create_four_class_dataloader,
)

from vision.severity_phase2.model import (
    DEFAULT_SOURCE_CHECKPOINT,
    BASELINE_SHA256,
    create_four_class_model,
    parameter_summary,
    sha256_file,
)

from vision.severity_phase2.metrics import (
    confusion_matrix,
    calculate_metrics,
)


OUTPUT_ROOT = Path(
    "checkpoints/severity_phase2"
)


@dataclass
class TrainConfig:

    manifest: Path = DEFAULT_MANIFEST

    data_root: Path = DEFAULT_DATA_ROOT

    source_checkpoint: Path = (
        DEFAULT_SOURCE_CHECKPOINT
    )

    output_dir: Path = (
        OUTPUT_ROOT / "baseline_run_01"
    )

    epochs: int = 15

    batch_size: int = 4

    learning_rate: float = 1e-4

    weight_decay: float = 1e-4

    patience: int = 4

    min_delta: float = 1e-4

    seed: int = 42

    device: str = "cuda"

    log_every: int = 25


def set_seed(seed):

    random.seed(seed)

    np.random.seed(seed)

    torch.manual_seed(seed)

    if torch.cuda.is_available():

        torch.cuda.manual_seed_all(seed)

    torch.backends.cudnn.benchmark = False


def get_device(name):

    if name == "auto":

        name = (

            "cuda"

            if torch.cuda.is_available()

            else "cpu"
        )

    if name not in ("cpu", "cuda"):

        raise ValueError(
            f"Unsupported device: {name}"
        )

    if (
        name == "cuda"
        and not torch.cuda.is_available()
    ):

        raise RuntimeError(
            "CUDA requested but unavailable."
        )

    return torch.device(name)


def validate_config(config):

    if config.epochs < 1:

        raise ValueError(
            "Epoch count must be positive."
        )

    if config.batch_size < 1:

        raise ValueError(
            "Batch size must be positive."
        )

    if not (
        math.isfinite(config.learning_rate)
        and config.learning_rate > 0
    ):

        raise ValueError(
            "Learning rate must be positive."
        )

    if not (
        math.isfinite(config.weight_decay)
        and config.weight_decay >= 0
    ):

        raise ValueError(
            "Invalid weight decay."
        )

    if config.patience < 1:

        raise ValueError(
            "Patience must be positive."
        )

    if not (
        math.isfinite(config.min_delta)
        and config.min_delta >= 0
    ):

        raise ValueError(
            "Invalid min_delta."
        )

    if config.log_every < 1:

        raise ValueError(
            "log_every must be positive."
        )

    if not 0 <= config.seed < 2**32 - config.epochs:

        raise ValueError(
            "Invalid random seed."
        )

    output = config.output_dir.resolve()

    allowed = OUTPUT_ROOT.resolve()

    if (
        output == allowed
        or not output.is_relative_to(allowed)
    ):

        raise ValueError(
            "Output must be inside "
            "checkpoints/severity_phase2."
        )

    return True


def config_dictionary(config):

    result = asdict(config)

    for key, value in result.items():

        if isinstance(value, Path):

            result[key] = str(
                value.resolve()
            )

    return result


class EarlyStopping:

    def __init__(
        self,
        patience=4,
        min_delta=1e-4,
    ):

        self.patience = patience

        self.min_delta = min_delta

        self.best = None

        self.best_epoch = None

        self.reference_best = None

        self.counter = 0

    def step(self, score, epoch):

        if (
            not math.isfinite(score)
            or not 0 <= score <= 1
        ):

            raise ValueError(
                "Invalid validation Macro-F1."
            )

        # Preserve the actual highest score,
        # even if improvement is very small.

        improved = (

            self.best is None

            or score > self.best
        )

        if improved:

            self.best = float(score)

            self.best_epoch = int(epoch)

        # min_delta controls patience rather
        # than suppressing the true best model.

        significant_improvement = (

            self.reference_best is None

            or score > (
                self.reference_best
                + self.min_delta
            )
        )

        if significant_improvement:

            self.reference_best = float(
                score
            )

            self.counter = 0

        else:

            self.counter += 1

        should_stop = (
            self.counter >= self.patience
        )

        return improved, should_stop

    def state_dict(self):

        return {

            "best": self.best,

            "best_epoch": self.best_epoch,

            "reference_best":
                self.reference_best,

            "counter": self.counter,

            "patience": self.patience,

            "min_delta": self.min_delta,
        }

    def load_state_dict(self, state):

        if (
            state["patience"] != self.patience
            or state["min_delta"] != self.min_delta
        ):

            raise ValueError(
                "Early stopping settings changed."
            )

        self.best = state["best"]

        self.best_epoch = state["best_epoch"]

        self.reference_best = (
            state["reference_best"]
        )

        self.counter = state["counter"]


def atomic_write_text(path, content):

    path = Path(path)

    path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    fd, temporary = tempfile.mkstemp(

        dir=path.parent,

        suffix=".tmp",
    )

    try:

        with os.fdopen(
            fd,
            "w",
            encoding="utf-8",
            newline="",
        ) as file:

            file.write(content)

        os.replace(
            temporary,
            path,
        )

    finally:

        if os.path.exists(temporary):

            os.unlink(temporary)


def write_json(path, data):

    atomic_write_text(

        path,

        json.dumps(

            data,

            indent=2,

            allow_nan=False,
        ),
    )


def atomic_save_checkpoint(path, payload):

    path = Path(path)

    path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    fd, temporary = tempfile.mkstemp(

        dir=path.parent,

        suffix=".tmp",
    )

    os.close(fd)

    try:

        torch.save(
            payload,
            temporary,
        )

        os.replace(
            temporary,
            path,
        )

    finally:

        if os.path.exists(temporary):

            os.unlink(temporary)


def create_loaders(config):

    train_loader = (
        create_four_class_dataloader(

            manifest_path=config.manifest,

            data_root=config.data_root,

            split="train",

            batch_size=config.batch_size,

            shuffle=True,

            seed=config.seed,
        )
    )

    validation_loader = (
        create_four_class_dataloader(

            manifest_path=config.manifest,

            data_root=config.data_root,

            split="validation",

            batch_size=config.batch_size,

            shuffle=False,

            seed=config.seed,
        )
    )

    return train_loader, validation_loader


def check_readiness(config):

    validate_config(config)

    if not config.manifest.is_file():

        raise FileNotFoundError(
            config.manifest
        )

    if not config.source_checkpoint.is_file():

        raise FileNotFoundError(
            config.source_checkpoint
        )

    baseline_hash = sha256_file(
        config.source_checkpoint
    )

    if baseline_hash != BASELINE_SHA256:

        raise RuntimeError(
            "Original checkpoint fingerprint mismatch."
        )

    device = get_device(
        config.device
    )

    train_loader, val_loader = create_loaders(
        config
    )

    report = {

        "ready": True,

        "device": str(device),

        "manifest": str(
            config.manifest.resolve()
        ),

        "manifest_sha256": sha256_file(
            config.manifest
        ),

        "source_checkpoint_sha256":
            baseline_hash,

        "classes": list(CLASS_NAMES),

        "class_to_index": CLASS_TO_INDEX,

        "training_images": len(
            train_loader.dataset
        ),

        "validation_images": len(
            val_loader.dataset
        ),

        "training_class_counts":
            train_loader.dataset.class_counts,

        "validation_class_counts":
            val_loader.dataset.class_counts,

        "training_batches": len(
            train_loader
        ),

        "validation_batches": len(
            val_loader
        ),

        "output_dir": str(
            config.output_dir.resolve()
        ),

        "training_started": False,

        "test_split_used": False,
    }

    return report, train_loader, val_loader


def run_epoch(
    model,
    loader,
    criterion,
    device,
    epoch,
    optimizer=None,
    log_every=25,
):

    training = optimizer is not None

    model.train(training)

    if training:

        if model.model.features.training:

            raise RuntimeError(
                "Frozen backbone entered training mode."
            )

    matrix = torch.zeros(

        (NUM_CLASSES, NUM_CLASSES),

        dtype=torch.long,
    )

    total_loss = 0.0

    total_images = 0

    total_batches = len(loader)

    start = time.perf_counter()

    with torch.set_grad_enabled(training):

        for batch_index, (images, labels) in enumerate(

            loader,

            start=1,
        ):

            images = images.to(device)

            labels = labels.to(device)

            if training:

                optimizer.zero_grad(
                    set_to_none=True
                )

            logits = model(images)

            if logits.shape != (
                len(labels),
                NUM_CLASSES,
            ):

                raise RuntimeError(
                    "Incorrect output tensor shape."
                )

            loss = criterion(
                logits,
                labels,
            )

            if not torch.isfinite(loss).item():

                raise RuntimeError(
                    "Non-finite loss detected."
                )

            if training:

                loss.backward()

                optimizer.step()

            batch_size = len(labels)

            total_images += batch_size

            total_loss += (

                loss.detach().item()
                * batch_size
            )

            matrix += confusion_matrix(

                logits.detach(),

                labels.detach(),
            )

            if (
                batch_index % log_every == 0

                or batch_index == total_batches
            ):

                stage = (

                    "TRAIN"

                    if training

                    else "VALIDATION"
                )

                elapsed = (
                    time.perf_counter()
                    - start
                )

                print(

                    f"Epoch {epoch:02d} | "

                    f"{stage:<10} | "

                    f"Batch {batch_index}/"

                    f"{total_batches} | "

                    f"Loss: "

                    f"{total_loss / total_images:.4f} | "

                    f"Elapsed: {elapsed:.1f}s",

                    flush=True,
                )

    if total_images == 0:

        raise RuntimeError(
            "No images processed."
        )

    if device.type == "cuda":

        torch.cuda.synchronize()

    elapsed = (
        time.perf_counter() - start
    )

    return {

        "loss": (
            total_loss / total_images
        ),

        "elapsed_seconds": elapsed,

        "images_per_second": (
            total_images / elapsed
            if elapsed > 0
            else None
        ),

        **calculate_metrics(matrix),
    }


def create_checkpoint(
    model,
    optimizer,
    epoch,
    history,
    stopper,
    settings,
    readiness,
    best_model_state,
):

    return {

        "epoch": int(epoch),

        "model_state_dict":
            model.state_dict(),

        "optimizer_state_dict":
            optimizer.state_dict(),

        "best_model_state_dict":
            best_model_state,

        "classes": list(CLASS_NAMES),

        "class_to_index": CLASS_TO_INDEX,

        "architecture":
            "mobilenet_v3_small",

        "preprocessing":
            "IMAGENET1K_V1",

        "experiment_type":
            "phase2_frozen_backbone",

        "backbone_frozen": True,

        "best_macro_f1":
            stopper.best,

        "best_epoch":
            stopper.best_epoch,

        "early_stopping":
            stopper.state_dict(),

        "history": history,

        "config": settings,

        "manifest_sha256":
            readiness["manifest_sha256"],

        "source_checkpoint_sha256":
            readiness["source_checkpoint_sha256"],
    }


def load_resume_checkpoint(
    config,
    readiness,
):

    path = (
        config.output_dir / "last.pt"
    )

    if not path.is_file():

        raise FileNotFoundError(path)

    checkpoint = torch.load(

        path,

        map_location="cpu",

        weights_only=True,
    )

    if checkpoint.get("experiment_type") != (
        "phase2_frozen_backbone"
    ):

        raise ValueError(
            "Incorrect experiment type."
        )

    if tuple(checkpoint["classes"]) != CLASS_NAMES:

        raise ValueError(
            "Checkpoint classes mismatch."
        )

    if checkpoint["class_to_index"] != CLASS_TO_INDEX:

        raise ValueError(
            "Class mapping changed."
        )

    if checkpoint["architecture"] != (
        "mobilenet_v3_small"
    ):

        raise ValueError(
            "Architecture mismatch."
        )

    if checkpoint["preprocessing"] != (
        "IMAGENET1K_V1"
    ):

        raise ValueError(
            "Preprocessing mismatch."
        )

    for key in (

        "manifest_sha256",

        "source_checkpoint_sha256",
    ):

        if checkpoint[key] != readiness[key]:

            raise RuntimeError(
                f"Resume fingerprint mismatch: {key}"
            )

    saved_config = checkpoint["config"]

    current_config = config_dictionary(
        config
    )

    for key, current in current_config.items():

        # Epoch limit can be increased.
        # Progress logging may be changed.

        if key in ("epochs", "log_every"):

            continue

        if saved_config.get(key) != current:

            raise ValueError(
                f"Resume configuration changed: {key}"
            )

    if config.epochs < saved_config["epochs"]:

        raise ValueError(
            "Cannot reduce original epoch limit."
        )

    history = checkpoint["history"]

    if not history:

        raise ValueError(
            "Checkpoint history is empty."
        )

    expected_epochs = list(
        range(1, len(history) + 1)
    )

    actual_epochs = [

        row["epoch"]

        for row in history
    ]

    if actual_epochs != expected_epochs:

        raise ValueError(
            "Checkpoint history is inconsistent."
        )

    if checkpoint["epoch"] != actual_epochs[-1]:

        raise ValueError(
            "Last epoch mismatch."
        )

    if checkpoint["epoch"] >= config.epochs:

        raise ValueError(
            "Requested epoch limit already reached."
        )

    if checkpoint["early_stopping"]["counter"] >= (
        config.patience
    ):

        raise ValueError(
            "Experiment already stopped early."
        )

    return checkpoint


def save_history(output_dir, history):

    history_text = "".join(

        json.dumps(
            row,
            allow_nan=False,
        ) + "\n"

        for row in history
    )

    atomic_write_text(

        output_dir / "history.jsonl",

        history_text,
    )

    from io import StringIO

    buffer = StringIO(newline="")

    fields = [

        "epoch",

        "train_loss",

        "validation_loss",

        "train_accuracy",

        "validation_accuracy",

        "train_macro_f1",

        "validation_macro_f1",

        "train_seconds",

        "validation_seconds",

        "peak_gpu_allocated_mib",
    ]

    writer = csv.DictWriter(

        buffer,

        fieldnames=fields,
    )

    writer.writeheader()

    for row in history:

        writer.writerow({

            "epoch": row["epoch"],

            "train_loss":
                row["training"]["loss"],

            "validation_loss":
                row["validation"]["loss"],

            "train_accuracy":
                row["training"]["accuracy"],

            "validation_accuracy":
                row["validation"]["accuracy"],

            "train_macro_f1":
                row["training"]["macro_f1"],

            "validation_macro_f1":
                row["validation"]["macro_f1"],

            "train_seconds":
                row["training"]["elapsed_seconds"],

            "validation_seconds":
                row["validation"]["elapsed_seconds"],

            "peak_gpu_allocated_mib":
                row["peak_gpu_allocated_mib"],
        })

    atomic_write_text(

        output_dir / "training_curves.csv",

        buffer.getvalue(),
    )


def save_best_model(
    output_dir,
    best_model_state,
    best_epoch,
    best_macro_f1,
    readiness,
):

    payload = {

        "epoch": best_epoch,

        "model_state_dict": best_model_state,

        "classes": list(CLASS_NAMES),

        "class_to_index": CLASS_TO_INDEX,

        "architecture":
            "mobilenet_v3_small",

        "preprocessing":
            "IMAGENET1K_V1",

        "experiment_type":
            "phase2_frozen_backbone",

        "backbone_frozen": True,

        "best_macro_f1": best_macro_f1,

        "manifest_sha256":
            readiness["manifest_sha256"],

        "source_checkpoint_sha256":
            readiness["source_checkpoint_sha256"],
    }

    atomic_save_checkpoint(

        output_dir / "best.pt",

        payload,
    )


def verify_frozen_backbone(model, original):

    current = (
        model.model.features.state_dict()
    )

    if set(current) != set(original):

        raise RuntimeError(
            "Frozen backbone structure changed."
        )

    for key, value in current.items():

        if not torch.equal(

            value.detach().cpu(),

            original[key],
        ):

            raise RuntimeError(
                f"Frozen backbone changed: {key}"
            )


def print_metrics(metrics):

    print(
        f"Accuracy: "
        f"{metrics['accuracy'] * 100:.2f}%"
    )

    print(
        f"Macro-F1: "
        f"{metrics['macro_f1']:.4f}"
    )

    print("\nClass-wise validation metrics:")

    for name in CLASS_NAMES:

        item = metrics["per_class"][name]

        print(

            f"{name:<8} | "

            f"P: {item['precision']:.4f} | "

            f"R: {item['recall']:.4f} | "

            f"F1: {item['f1']:.4f} | "

            f"Support: {item['support']}"
        )

    print(
        "\nConfusion matrix "
        "(rows=actual, columns=predicted)"
    )

    print("Class order:", CLASS_NAMES)

    for row in metrics["confusion_matrix"]:

        print(row)


def execute_training(
    config,
    resume=False,
):

    readiness, train_loader, val_loader = (
        check_readiness(config)
    )

    output = config.output_dir

    settings = config_dictionary(
        config
    )

    if resume:

        resume_state = load_resume_checkpoint(

            config,

            readiness,
        )

    else:

        if output.exists():

            raise FileExistsError(

                f"Output directory already exists: "

                f"{output}. Use --resume or "
                "choose a different output directory."
            )

        resume_state = None

    set_seed(config.seed)

    device = get_device(
        config.device
    )

    model = create_four_class_model(

        source_checkpoint=config.source_checkpoint,

        device=device,
    )

    original_backbone = {

        key: value.detach().cpu().clone()

        for key, value in (
            model.model.features.state_dict().items()
        )
    }

    optimizer = torch.optim.AdamW(

        [

            parameter

            for parameter in model.parameters()

            if parameter.requires_grad
        ],

        lr=config.learning_rate,

        weight_decay=config.weight_decay,
    )

    criterion = nn.CrossEntropyLoss()

    stopper = EarlyStopping(

        patience=config.patience,

        min_delta=config.min_delta,
    )

    if resume_state is not None:

        model.load_state_dict(

            resume_state["model_state_dict"],

            strict=True,
        )

        optimizer.load_state_dict(

            resume_state["optimizer_state_dict"]
        )

        stopper.load_state_dict(

            resume_state["early_stopping"]
        )

        history = resume_state["history"]

        best_model_state = (
            resume_state["best_model_state_dict"]
        )

        start_epoch = (
            resume_state["epoch"] + 1
        )

        verify_frozen_backbone(

            model,

            original_backbone,
        )

        # last.pt is the authoritative state.
        # Rebuild reports and best.pt if execution
        # previously stopped during report saving.

        save_best_model(

            output,

            best_model_state,

            stopper.best_epoch,

            stopper.best,

            readiness,
        )

        save_history(
            output,
            history,
        )

        del resume_state

    else:

        history = []

        best_model_state = None

        start_epoch = 1

        output.mkdir(

            parents=True,

            exist_ok=False,
        )

    write_json(

        output / "config.json",

        {

            **settings,

            "manifest_sha256":
                readiness["manifest_sha256"],

            "source_checkpoint_sha256":
                readiness["source_checkpoint_sha256"],

            "classes": list(CLASS_NAMES),

            "parameters":
                parameter_summary(model),

            "torch_version":
                str(torch.__version__),

            "cuda_version":
                torch.version.cuda,

            "precision": "FP32",

            "augmentation": False,
        },
    )

    print("=" * 70)

    print(
        "PHASE II - FOUR-CLASS CLASSIFIER TRAINING"
    )

    print("=" * 70)

    print("Resume:", resume)

    print("Device:", device)

    print("Start epoch:", start_epoch)

    print("Maximum epochs:", config.epochs)

    print("Batch size:", config.batch_size)

    print("Learning rate:", config.learning_rate)

    print(
        "Parameter summary:",
        parameter_summary(model),
    )

    print("Test split: EXCLUDED")

    print("Output directory:", output.resolve())

    stop_reason = "maximum_epochs_reached"

    try:

        for epoch in range(

            start_epoch,

            config.epochs + 1,
        ):

            # Make each epoch's random sequence
            # reproducible after checkpoint resumption.

            epoch_seed = config.seed + epoch

            set_seed(epoch_seed)

            train_loader.generator.manual_seed(
                epoch_seed
            )

            val_loader.generator.manual_seed(
                epoch_seed
            )

            if device.type == "cuda":

                torch.cuda.reset_peak_memory_stats()

            print(
                f"\nSTARTING EPOCH "
                f"{epoch}/{config.epochs}",
                flush=True,
            )

            train_metrics = run_epoch(

                model=model,

                loader=train_loader,

                criterion=criterion,

                device=device,

                epoch=epoch,

                optimizer=optimizer,

                log_every=config.log_every,
            )

            validation_metrics = run_epoch(

                model=model,

                loader=val_loader,

                criterion=criterion,

                device=device,

                epoch=epoch,

                optimizer=None,

                log_every=config.log_every,
            )

            verify_frozen_backbone(

                model,

                original_backbone,
            )

            improved, should_stop = stopper.step(

                validation_metrics["macro_f1"],

                epoch,
            )

            if improved:

                best_model_state = {

                    key: value.detach().cpu().clone()

                    for key, value in (
                        model.state_dict().items()
                    )
                }

            peak_allocated = None

            peak_reserved = None

            if device.type == "cuda":

                peak_allocated = (

                    torch.cuda.max_memory_allocated()

                    / 1024**2
                )

                peak_reserved = (

                    torch.cuda.max_memory_reserved()

                    / 1024**2
                )

            record = {

                "epoch": epoch,

                "training": train_metrics,

                "validation": validation_metrics,

                "best_macro_f1": stopper.best,

                "best_epoch": stopper.best_epoch,

                "early_stopping_counter":
                    stopper.counter,

                "peak_gpu_allocated_mib":
                    peak_allocated,

                "peak_gpu_reserved_mib":
                    peak_reserved,
            }

            history.append(record)

            payload = create_checkpoint(

                model=model,

                optimizer=optimizer,

                epoch=epoch,

                history=history,

                stopper=stopper,

                settings=settings,

                readiness=readiness,

                best_model_state=best_model_state,
            )

            # Commit the complete epoch state first.
            # All other reports can be recovered from it.

            atomic_save_checkpoint(

                output / "last.pt",

                payload,
            )

            if improved or not (output / "best.pt").exists():

                save_best_model(

                    output,

                    best_model_state,

                    stopper.best_epoch,

                    stopper.best,

                    readiness,
                )

            save_history(
                output,
                history,
            )

            print("\n" + "=" * 65)

            print(
                f"EPOCH {epoch}/{config.epochs} COMPLETE"
            )

            print("=" * 65)

            print(
                f"Training loss: "
                f"{train_metrics['loss']:.4f}"
            )

            print(
                f"Training accuracy: "
                f"{train_metrics['accuracy'] * 100:.2f}%"
            )

            print(
                f"Validation loss: "
                f"{validation_metrics['loss']:.4f}"
            )

            print_metrics(validation_metrics)

            if peak_allocated is not None:

                print(
                    f"\nPeak allocated VRAM: "
                    f"{peak_allocated:.3f} MiB"
                )

                print(
                    f"Peak reserved VRAM: "
                    f"{peak_reserved:.3f} MiB"
                )

            print(
                f"\nBest epoch: "
                f"{stopper.best_epoch}"
            )

            print(
                f"Best validation Macro-F1: "
                f"{stopper.best:.4f}"
            )

            print(
                f"Early stopping counter: "
                f"{stopper.counter}/{config.patience}"
            )

            if improved:

                print(
                    "[SAVED] Best checkpoint updated."
                )

            print(
                "[SAVED] Latest checkpoint and history."
            )

            print(
                "[PASS] Frozen backbone unchanged.",
                flush=True,
            )

            if should_stop:

                stop_reason = "early_stopping"

                print(
                    "\nEarly stopping triggered."
                )

                break

    except KeyboardInterrupt:

        stop_reason = "interrupted"

        print(
            "\nTraining interrupted by user."
        )

        print(
            "Only the latest fully saved epoch "
            "will be used for resumption."
        )

    finally:

        if sha256_file(
            config.source_checkpoint
        ) != readiness["source_checkpoint_sha256"]:

            raise RuntimeError(
                "Original Phase I checkpoint changed!"
            )

        print(
            "\n[PASS] Original checkpoint unchanged."
        )

    last_path = output / "last.pt"

    if not last_path.is_file():

        print(
            "No completed epoch checkpoint is available."
        )

        print(
            "Use a new output directory to restart."
        )

        return

    # Recover the authoritative completed state,
    # including after interruption during saving.

    completed = torch.load(

        last_path,

        map_location="cpu",

        weights_only=True,
    )

    history = completed["history"]

    best_epoch = completed["best_epoch"]

    best_record = next(

        row

        for row in history

        if row["epoch"] == best_epoch
    )

    save_best_model(

        output,

        completed["best_model_state_dict"],

        best_epoch,

        completed["best_macro_f1"],

        readiness,
    )

    save_history(
        output,
        history,
    )

    summary = {

        "status": stop_reason,

        "completed_epochs": len(history),

        "best_epoch": best_epoch,

        "best_validation_macro_f1":
            completed["best_macro_f1"],

        "best_validation_accuracy":
            best_record["validation"]["accuracy"],

        "best_validation_metrics":
            best_record["validation"],

        "last_validation_metrics":
            history[-1]["validation"],

        "source_checkpoint_preserved": True,

        "test_split_used": False,

        "limitations": [

            "Medium Rain is synthetically interpolated.",

            "Validation is not independent natural "
            "Medium Rain evaluation.",

            "Confidence thresholds are not calibrated.",
        ],
    }

    write_json(

        output / "training_summary.json",

        summary,
    )

    print("\n" + "=" * 70)

    print("TRAINING SUMMARY")

    print("=" * 70)

    print("Stop reason:", stop_reason)

    print("Completed epochs:", len(history))

    print("Best epoch:", best_epoch)

    print_metrics(
        best_record["validation"]
    )

    print("\nBest checkpoint:", output / "best.pt")

    print("Last checkpoint:", output / "last.pt")

    print("History:", output / "history.jsonl")

    print(
        "Summary:",
        output / "training_summary.json",
    )

    print(
        "Training curves:",
        output / "training_curves.csv",
    )

    print("Original Phase I checkpoint preserved.")

    print("No test images accessed.")


def parse_args():

    parser = argparse.ArgumentParser(

        description=(
            "Train the Phase II four-class classifier"
        )
    )

    parser.add_argument(
        "--execute-training",
        action="store_true",
    )

    parser.add_argument(
        "--resume",
        action="store_true",
    )

    parser.add_argument(
        "--manifest",
        type=Path,
        default=DEFAULT_MANIFEST,
    )

    parser.add_argument(
        "--data-root",
        type=Path,
        default=DEFAULT_DATA_ROOT,
    )

    parser.add_argument(
        "--source-checkpoint",
        type=Path,
        default=DEFAULT_SOURCE_CHECKPOINT,
    )

    parser.add_argument(
        "--output-dir",
        type=Path,
        default=OUTPUT_ROOT / "baseline_run_01",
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
        "--weight-decay",
        type=float,
        default=1e-4,
    )

    parser.add_argument(
        "--patience",
        type=int,
        default=4,
    )

    parser.add_argument(
        "--min-delta",
        type=float,
        default=1e-4,
    )

    parser.add_argument(
        "--seed",
        type=int,
        default=42,
    )

    parser.add_argument(
        "--device",
        choices=("auto", "cpu", "cuda"),
        default="cuda",
    )

    parser.add_argument(
        "--log-every",
        type=int,
        default=25,
    )

    return parser.parse_args()


def main():

    args = parse_args()

    config = TrainConfig(

        manifest=args.manifest,

        data_root=args.data_root,

        source_checkpoint=args.source_checkpoint,

        output_dir=args.output_dir,

        epochs=args.epochs,

        batch_size=args.batch_size,

        learning_rate=args.learning_rate,

        weight_decay=args.weight_decay,

        patience=args.patience,

        min_delta=args.min_delta,

        seed=args.seed,

        device=args.device,

        log_every=args.log_every,
    )

    if not args.execute_training:

        report, _, _ = check_readiness(
            config
        )

        if args.resume:

            state = load_resume_checkpoint(

                config,

                report,
            )

            report["resume_ready"] = True

            report["last_completed_epoch"] = (
                state["epoch"]
            )

            report["next_epoch"] = (
                state["epoch"] + 1
            )

        elif config.output_dir.exists():

            raise FileExistsError(
                config.output_dir
            )

        print(json.dumps(report, indent=2))

        print(
            "\n[PASS] Training readiness check."
        )

        print("No training performed.")

        return

    execute_training(

        config,

        resume=args.resume,
    )


if __name__ == "__main__":

    main()
