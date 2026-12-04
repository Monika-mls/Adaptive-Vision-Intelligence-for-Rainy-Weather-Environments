"""Compare global and local-patch severity inference."""

import csv
import json
import time

from pathlib import Path
from datetime import datetime

import torch

from PIL import Image, ImageOps

from torchvision import transforms

from vision.severity.predict import preprocess_image

from vision.severity_phase2.dataset import (
    CLASS_NAMES,
    CLASS_TO_INDEX,
    DEFAULT_MANIFEST,
    DEFAULT_DATA_ROOT,
    load_verified_manifest,
    resolve_image_path,
)

from vision.severity_phase2.model import (
    create_four_class_model,
    sha256_file,
)

from vision.severity_phase2.metrics import (
    confusion_matrix,
    calculate_metrics,
)


CHECKPOINT = Path(
    "checkpoints/severity_phase2/"
    "baseline_run_01/best.pt"
)

OUTPUT_ROOT = Path(
    "outputs/severity_phase2/"
    "preprocessing_comparison"
)

PATCH_SIZE = 224

PATCH_TRANSFORM = transforms.Compose([
    transforms.ToTensor(),

    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225],
    ),
])


def extract_patches(image, patch_size=PATCH_SIZE):

    if patch_size < 1:
        raise ValueError("Invalid patch size.")

    image = image.convert("RGB")

    width, height = image.size

    # Upscale only when an image is too small
    # to provide a complete patch.

    if width < patch_size or height < patch_size:

        scale = max(
            patch_size / width,
            patch_size / height,
        )

        image = image.resize(
            (
                max(patch_size, round(width * scale)),
                max(patch_size, round(height * scale)),
            ),
            Image.Resampling.BILINEAR,
        )

        width, height = image.size

    right = width - patch_size
    bottom = height - patch_size

    positions = [
        (0, 0),
        (right, 0),
        (0, bottom),
        (right, bottom),
        (right // 2, bottom // 2),
    ]

    # Avoid repeated crops when dimensions
    # are close to the patch size.

    positions = list(dict.fromkeys(positions))

    patches = []

    for x, y in positions:

        patch = image.crop(
            (
                x,
                y,
                x + patch_size,
                y + patch_size,
            )
        )

        patches.append(patch)

    return patches


def build_patch_batch(path):

    with Image.open(path) as opened:

        image = ImageOps.exif_transpose(
            opened
        ).convert("RGB")

    patches = extract_patches(image)

    return torch.stack([
        PATCH_TRANSFORM(patch)
        for patch in patches
    ])


def load_trained_model(device):

    if not CHECKPOINT.is_file():
        raise FileNotFoundError(CHECKPOINT)

    checkpoint = torch.load(
        CHECKPOINT,
        map_location="cpu",
        weights_only=True,
    )

    if tuple(checkpoint["classes"]) != CLASS_NAMES:
        raise ValueError("Class order mismatch.")

    if checkpoint["class_to_index"] != CLASS_TO_INDEX:
        raise ValueError("Class mapping mismatch.")

    if checkpoint["manifest_sha256"] != sha256_file(
        DEFAULT_MANIFEST
    ):
        raise RuntimeError("Manifest mismatch.")

    if checkpoint["architecture"] != "mobilenet_v3_small":
        raise ValueError("Architecture mismatch.")

    if checkpoint["preprocessing"] != "IMAGENET1K_V1":
        raise ValueError("Preprocessing mismatch.")

    model = create_four_class_model(
        device="cpu"
    )

    model.load_state_dict(
        checkpoint["model_state_dict"],
        strict=True,
    )

    return model.to(device).eval()


@torch.inference_mode()
def predict_image(model, path, device):

    # Existing global preprocessing.

    global_batch, _ = preprocess_image(path)

    global_probabilities = torch.softmax(
        model(global_batch.to(device)),
        dim=1,
    ).squeeze(0)

    # Local patch preprocessing.

    patch_batch = build_patch_batch(path)

    patch_probabilities = torch.softmax(
        model(patch_batch.to(device)),
        dim=1,
    )

    local_probabilities = (
        patch_probabilities.mean(dim=0)
    )

    # Equal-weight hybrid experiment.

    hybrid_probabilities = (
        0.5 * global_probabilities
        + 0.5 * local_probabilities
    )

    results = {
        "global": global_probabilities.cpu(),
        "patch": local_probabilities.cpu(),
        "hybrid": hybrid_probabilities.cpu(),
    }

    for probabilities in results.values():

        if not torch.isfinite(probabilities).all():
            raise RuntimeError("Non-finite probabilities.")

        if not torch.isclose(
            probabilities.sum(),
            torch.tensor(1.0),
            atol=1e-6,
        ):
            raise RuntimeError("Invalid probabilities.")

    return results, len(patch_batch)


def main():

    device = torch.device(
        "cuda"
        if torch.cuda.is_available()
        else "cpu"
    )

    checkpoint_hash = sha256_file(CHECKPOINT)

    records = load_verified_manifest(
        DEFAULT_MANIFEST
    )

    records = [
        record
        for record in records
        if record["split"] == "validation"
    ]

    model = load_trained_model(device)

    methods = (
        "global",
        "patch",
        "hybrid",
    )

    matrices = {
        method: torch.zeros(
            (4, 4),
            dtype=torch.long,
        )
        for method in methods
    }

    predictions = []

    start = time.perf_counter()

    print("=" * 65)
    print("PHASE II - PREPROCESSING COMPARISON")
    print("=" * 65)

    print("Device:", device)
    print("Validation images:", len(records))
    print("Patch dimensions:", PATCH_SIZE)
    print("Training: DISABLED")

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats()

    for index, record in enumerate(
        records,
        start=1,
    ):

        path = resolve_image_path(
            DEFAULT_DATA_ROOT,
            record["image_path"],
        )

        label = int(record["label_index"])

        results, patch_count = predict_image(
            model,
            path,
            device,
        )

        row = {
            "image_path": record["image_path"],
            "scene_group_id": record["scene_group_id"],
            "actual_severity": record["severity"],
            "label_source": record["label_source"],
            "patch_count": patch_count,
        }

        for method, probabilities in results.items():

            prediction = int(
                probabilities.argmax().item()
            )

            confidence = float(
                probabilities.max().item()
            )

            matrices[method] += confusion_matrix(
                probabilities.unsqueeze(0),
                torch.tensor([label]),
            )

            row[f"{method}_prediction"] = (
                CLASS_NAMES[prediction]
            )

            row[f"{method}_confidence"] = confidence

            for class_index, class_name in enumerate(
                CLASS_NAMES
            ):

                row[f"{method}_prob_{class_index}"] = (
                    float(probabilities[class_index])
                )

        predictions.append(row)

        if index % 25 == 0 or index == len(records):

            print(
                f"Processed {index}/{len(records)}",
                flush=True,
            )

    elapsed = time.perf_counter() - start

    report = {
        "checkpoint": str(CHECKPOINT),
        "checkpoint_sha256": checkpoint_hash,
        "device": str(device),
        "validation_images": len(records),
        "patch_size": PATCH_SIZE,
        "class_order": list(CLASS_NAMES),
        "elapsed_seconds": elapsed,
        "methods": {},
        "training_performed": False,
        "test_split_used": False,
        "limitations": [
            "Existing model was trained on global crops.",
            "Patch inference is an exploratory experiment.",
            "Hybrid weights are not calibrated.",
            "Medium Rain validation is synthetic.",
        ],
    }

    for method in methods:

        metrics = calculate_metrics(
            matrices[method]
        )

        report["methods"][method] = metrics

        print("\n" + method.upper())

        print(
            f"Accuracy: "
            f"{metrics['accuracy'] * 100:.2f}%"
        )

        print(
            f"Macro-F1: "
            f"{metrics['macro_f1']:.4f}"
        )

        for name in CLASS_NAMES:

            values = metrics["per_class"][name]

            print(
                f"{name:<8} | "
                f"Recall: {values['recall']:.4f} | "
                f"F1: {values['f1']:.4f}"
            )

        print("Confusion matrix:")

        for row in metrics["confusion_matrix"]:
            print(row)

    if device.type == "cuda":

        report["peak_gpu_allocated_mib"] = (
            torch.cuda.max_memory_allocated()
            / 1024**2
        )

    if sha256_file(CHECKPOINT) != checkpoint_hash:

        raise RuntimeError(
            "Trained checkpoint changed."
        )

    run_id = datetime.now().strftime(
        "%Y%m%d_%H%M%S_%f"
    )

    output = OUTPUT_ROOT / run_id

    output.mkdir(
        parents=True,
        exist_ok=False,
    )

    (output / "comparison_report.json").write_text(
        json.dumps(
            report,
            indent=2,
            allow_nan=False,
        ),
        encoding="utf-8",
    )

    with (output / "predictions.csv").open(
        "w",
        encoding="utf-8",
        newline="",
    ) as file:

        writer = csv.DictWriter(
            file,
            fieldnames=list(predictions[0]),
        )

        writer.writeheader()
        writer.writerows(predictions)

    print("\nOutput directory:", output)

    print("[PASS] Checkpoint unchanged.")

    print("No model training performed.")
    print("No test images accessed.")


if __name__ == "__main__":

    main()