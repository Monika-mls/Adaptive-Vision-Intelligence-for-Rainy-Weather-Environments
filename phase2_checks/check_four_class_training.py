"""Phase II four-class classifier training preflight."""

import argparse
import json
import random

from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

from vision.severity_phase2.dataset import (
    CLASS_NAMES,
    DEFAULT_MANIFEST,
    DEFAULT_DATA_ROOT,
    FourClassSeverityDataset,
    create_four_class_dataloader,
)

from vision.severity_phase2.model import (
    DEFAULT_SOURCE_CHECKPOINT,
    create_four_class_model,
    parameter_summary,
    sha256_file,
)


SEED = 42


def set_seed(seed):

    random.seed(seed)

    np.random.seed(seed)

    torch.manual_seed(seed)

    if torch.cuda.is_available():

        torch.cuda.manual_seed_all(seed)


def print_section(title):

    print("\n" + "=" * 65)

    print(title)

    print("=" * 65)


def balanced_batch(dataset):

    selected = {}

    for index, sample in enumerate(dataset.samples):

        label = sample["label"]

        if label not in selected:

            selected[label] = index

        if len(selected) == len(CLASS_NAMES):
            break

    if len(selected) != len(CLASS_NAMES):

        raise RuntimeError(
            "Could not construct balanced batch."
        )

    images = []
    labels = []

    for label in range(len(CLASS_NAMES)):

        image, target = dataset[selected[label]]

        images.append(image)

        labels.append(target)

    return torch.stack(images), torch.stack(labels)


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--manifest",
        type=Path,
        default=DEFAULT_MANIFEST,
    )

    parser.add_argument(
        "--device",
        choices=("cpu", "cuda"),
        default="cuda",
    )

    args = parser.parse_args()

    set_seed(SEED)

    device = torch.device(args.device)

    if device.type == "cuda":

        if not torch.cuda.is_available():

            raise RuntimeError(
                "CUDA is unavailable."
            )

        torch.cuda.empty_cache()

        torch.cuda.reset_peak_memory_stats()

    source_checkpoint = DEFAULT_SOURCE_CHECKPOINT

    original_hash = sha256_file(
        source_checkpoint
    )

    print_section(
        "PHASE II - FOUR-CLASS TRAINING PREFLIGHT"
    )

    print("Device:", device)

    print("Manifest:", args.manifest)

    print("Class order:", CLASS_NAMES)

    print_section("1. DATASET VERIFICATION")

    train_loader = create_four_class_dataloader(
        manifest_path=args.manifest,
        data_root=DEFAULT_DATA_ROOT,
        split="train",
        batch_size=4,
    )

    validation_loader = create_four_class_dataloader(
        manifest_path=args.manifest,
        data_root=DEFAULT_DATA_ROOT,
        split="validation",
        batch_size=4,
    )

    train_dataset = train_loader.dataset

    validation_dataset = validation_loader.dataset

    print("Training images:", len(train_dataset))

    print("Validation images:", len(validation_dataset))

    print("Training batches:", len(train_loader))

    print("Validation batches:", len(validation_loader))

    # Select one sample from each class.

    images, labels = balanced_batch(
        train_dataset
    )

    print_section("2. INPUT TENSOR VERIFICATION")

    print("Image batch shape:", list(images.shape))

    print("Label batch shape:", list(labels.shape))

    print("Image dtype:", images.dtype)

    print("Label dtype:", labels.dtype)

    print("Labels:", labels.tolist())

    print("Tensor minimum:", images.min().item())

    print("Tensor maximum:", images.max().item())

    assert images.shape == (4, 3, 224, 224)

    assert labels.tolist() == [0, 1, 2, 3]

    assert torch.isfinite(images).all()

    print("[PASS] Input batch verification.")

    print_section("3. TRANSFER LEARNING MODEL")

    model = create_four_class_model(
        source_checkpoint=source_checkpoint,
        device=device,
    )

    print(json.dumps(
        model.source_metadata,
        indent=2,
    ))

    print(json.dumps(
        parameter_summary(model),
        indent=2,
    ))

    assert model.model.classifier[3].out_features == 4

    model.train()

    assert not model.model.features.training

    assert all(
        not parameter.requires_grad
        for parameter
        in model.model.features.parameters()
    )

    print("[PASS] Four-class architecture.")

    print("[PASS] Backbone frozen.")

    print_section("4. FORWARD PROPAGATION")

    images = images.to(device)

    labels = labels.to(device)

    # Store feature weights and buffers to verify
    # that the frozen backbone does not change.

    frozen_before = {

        key: value.detach().cpu().clone()

        for key, value
        in model.model.features.state_dict().items()
    }

    head_before = (

        model.model.classifier[3]
        .weight.detach().cpu().clone()
    )

    logits = model(images)

    print("Logit shape:", list(logits.shape))

    print("Logits:")

    print(logits.detach().cpu())

    assert logits.shape == (4, 4)

    assert torch.isfinite(logits).all()

    print("[PASS] Forward propagation.")

    print_section("5. LOSS AND BACKPROPAGATION")

    criterion = nn.CrossEntropyLoss()

    optimizer = torch.optim.AdamW(

        [
            parameter
            for parameter in model.parameters()
            if parameter.requires_grad
        ],

        lr=1e-4,

        weight_decay=1e-4,
    )

    optimizer.zero_grad(set_to_none=True)

    loss = criterion(logits, labels)

    print("Initial loss:", loss.item())

    assert torch.isfinite(loss)

    loss.backward()

    head_gradient = (
        model.model.classifier[3].weight.grad
    )

    assert head_gradient is not None

    assert torch.isfinite(head_gradient).all()

    gradient_norm = head_gradient.norm().item()

    assert gradient_norm > 0

    assert all(
        parameter.grad is None
        for parameter
        in model.model.features.parameters()
    )

    print("Head gradient norm:", gradient_norm)

    print("[PASS] Backpropagation.")

    print("[PASS] No frozen backbone gradients.")

    print_section("6. TEMPORARY OPTIMIZER UPDATE")

    optimizer.step()

    head_after = (

        model.model.classifier[3]
        .weight.detach().cpu()
    )

    assert not torch.equal(
        head_before,
        head_after,
    )

    for key, value in (

        model.model.features.state_dict().items()

    ):

        assert torch.equal(

            frozen_before[key],

            value.detach().cpu(),

        ), f"Frozen backbone changed: {key}"

    print("[PASS] Classifier weights updated.")

    print("[PASS] Frozen weights unchanged.")

    print("[PASS] Frozen BatchNorm buffers unchanged.")

    print_section("7. VALIDATION INFERENCE")

    val_images, val_labels = next(
        iter(validation_loader)
    )

    val_images = val_images.to(device)

    probabilities = model.predict_proba(
        val_images
    )

    print(
        "Validation probability shape:",
        list(probabilities.shape),
    )

    print(
        "Probability sums:",
        probabilities.sum(dim=1).tolist(),
    )

    assert probabilities.shape == (
        len(val_labels),
        4,
    )

    assert torch.isfinite(probabilities).all()

    assert torch.allclose(

        probabilities.sum(dim=1),

        torch.ones(
            len(val_labels),
            device=device,
        ),

        atol=1e-6,
    )

    print("[PASS] Four-class probability generation.")

    print_section("8. GPU MEMORY VERIFICATION")

    if device.type == "cuda":

        torch.cuda.synchronize()

        free, total = torch.cuda.mem_get_info()

        print(
            "GPU:",
            torch.cuda.get_device_name(),
        )

        print(
            "Total GPU memory MiB:",
            round(total / 1024**2, 3),
        )

        print(
            "Current free GPU memory MiB:",
            round(free / 1024**2, 3),
        )

        print(
            "Peak allocated GPU memory MiB:",
            round(
                torch.cuda.max_memory_allocated()
                / 1024**2,
                3,
            ),
        )

        print(
            "Peak reserved GPU memory MiB:",
            round(
                torch.cuda.max_memory_reserved()
                / 1024**2,
                3,
            ),
        )

    else:

        print("CPU execution selected.")

    print_section("9. CHECKPOINT PROTECTION")

    assert sha256_file(
        source_checkpoint
    ) == original_hash

    print("[PASS] Original checkpoint unchanged.")

    print_section("PREFLIGHT COMPLETE")

    print("[PASS] Four-class model is operational.")

    print("Temporary optimizer updates: 1")

    print("Persistent checkpoints saved: 0")

    print("Full dataset training: NOT STARTED")

    print("Test split: NOT ACCESSED")

    print("Phase I files: UNCHANGED")


if __name__ == "__main__":

    main()