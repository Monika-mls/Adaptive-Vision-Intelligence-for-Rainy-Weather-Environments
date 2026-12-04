"""Cache frozen MobileNetV3 features for Phase II."""

import argparse
import hashlib
import time
from pathlib import Path

import torch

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
    sha256_file,
)

from vision.severity_phase2.train import (
    atomic_save_checkpoint,
    write_json,
)


OUTPUT = Path(
    "outputs/severity_phase2/feature_cache/global_v1"
)

FEATURE_DIM = 576
BATCH_SIZE = 4
SEED = 42


def backbone_fingerprint(model):

    digest = hashlib.sha256()

    for name, tensor in sorted(
        model.model.features.state_dict().items()
    ):

        tensor = tensor.detach().cpu().contiguous()

        digest.update(name.encode("utf-8"))
        digest.update(str(tensor.dtype).encode())
        digest.update(str(tuple(tensor.shape)).encode())
        digest.update(tensor.numpy().tobytes())

    return digest.hexdigest()


@torch.inference_mode()
def extract_features(model, images):

    if model.model.features.training:

        raise RuntimeError(
            "Feature extractor must be in eval mode."
        )

    features = model.model.features(images)

    features = model.model.avgpool(features)

    features = torch.flatten(features, 1)

    if features.ndim != 2:
        raise RuntimeError("Invalid feature dimensions.")

    if features.shape[1] != FEATURE_DIM:
        raise RuntimeError("Unexpected feature count.")

    if not torch.isfinite(features).all():
        raise RuntimeError("Non-finite features.")

    return features


@torch.inference_mode()
def cache_split(model, loader, device, split):

    features_list = []
    labels_list = []

    maximum_logit_error = 0.0

    start = time.perf_counter()

    for index, (images, labels) in enumerate(
        loader, start=1
    ):

        images = images.to(device)

        features = extract_features(model, images)

        # Verify that splitting the architecture
        # into backbone and head preserves inference.

        if index == 1:

            direct_logits = model(images)

            cached_logits = (
                model.model.classifier(features)
            )

            maximum_logit_error = (
                direct_logits - cached_logits
            ).abs().max().item()

            if not torch.allclose(
                direct_logits,
                cached_logits,
                atol=1e-5,
                rtol=1e-4,
            ):

                raise RuntimeError(
                    "Cached feature inference mismatch."
                )

        features_list.append(features.cpu())
        labels_list.append(labels.cpu())

        if index % 50 == 0 or index == len(loader):

            print(
                f"{split}: {index}/{len(loader)} "
                "batches completed",
                flush=True,
            )

    features = torch.cat(features_list, dim=0)

    labels = torch.cat(labels_list, dim=0)

    if len(features) != len(loader.dataset):
        raise RuntimeError("Feature count mismatch.")

    expected_labels = torch.tensor(
        [
            sample["label"]
            for sample in loader.dataset.samples
        ],
        dtype=torch.long,
    )

    if not torch.equal(labels, expected_labels):
        raise RuntimeError("Cached labels are misaligned.")

    if device.type == "cuda":
        torch.cuda.synchronize()

    elapsed = time.perf_counter() - start

    metadata = [
        {
            "path": str(sample["path"]),
            "scene_group_id": sample["scene_group_id"],
            "severity": sample["severity"],
            "label_source": sample["label_source"],
        }
        for sample in loader.dataset.samples
    ]

    return {
        "features": features,
        "labels": labels,
        "samples": metadata,
        "split": split,
        "elapsed_seconds": elapsed,
        "maximum_logit_error": maximum_logit_error,
    }


def verify_cache(payload, metadata, split):

    if payload["split"] != split:
        raise ValueError("Cache split mismatch.")

    if payload["metadata"] != metadata:
        raise ValueError("Cache metadata mismatch.")

    features = payload["features"]

    labels = payload["labels"]

    if features.ndim != 2:
        raise ValueError("Invalid cached features.")

    if features.shape[1] != FEATURE_DIM:
        raise ValueError("Invalid feature dimension.")

    if features.dtype != torch.float32:
        raise ValueError("Unexpected feature dtype.")

    if labels.dtype != torch.long:
        raise ValueError("Unexpected label dtype.")

    if labels.ndim != 1:
        raise ValueError("Invalid label dimensions.")

    if (
        len(features) != len(labels)
        or len(features) == 0
        or len(features) != len(payload["samples"])
    ):
        raise ValueError("Cache sample count mismatch.")

    if not torch.isfinite(features).all():
        raise ValueError("Non-finite cached features.")

    if (labels < 0).any() or (labels >= 4).any():
        raise ValueError("Invalid cached labels.")

    expected = torch.tensor(
        [
            CLASS_TO_INDEX[row["severity"]]
            for row in payload["samples"]
        ],
        dtype=torch.long,
    )

    if not torch.equal(labels, expected):
        raise ValueError("Cache label alignment mismatch.")

    if set(labels.tolist()) != set(range(4)):
        raise ValueError("Missing severity categories.")

    return True


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--device",
        choices=["cpu", "cuda"],
        default="cuda",
    )

    args = parser.parse_args()

    device = torch.device(args.device)

    if device.type == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA unavailable.")

    if OUTPUT.exists():

        raise FileExistsError(
            f"Cache directory already exists: {OUTPUT}"
        )

    torch.manual_seed(SEED)

    if device.type == "cuda":

        torch.cuda.manual_seed_all(SEED)

        torch.cuda.reset_peak_memory_stats()

    source_hash = sha256_file(
        DEFAULT_SOURCE_CHECKPOINT
    )

    model = create_four_class_model(device=device)

    model.eval()

    if any(
        parameter.requires_grad
        for parameter in model.model.features.parameters()
    ):
        raise RuntimeError("Backbone is not frozen.")

    backbone_hash = backbone_fingerprint(model)

    metadata = {
        "architecture": "mobilenet_v3_small",
        "preprocessing": "IMAGENET1K_V1",
        "feature_dim": FEATURE_DIM,
        "classes": list(CLASS_NAMES),
        "class_to_index": CLASS_TO_INDEX,
        "manifest_sha256": sha256_file(DEFAULT_MANIFEST),
        "source_checkpoint_sha256": source_hash,
        "backbone_sha256": backbone_hash,
        "batch_size": BATCH_SIZE,
        "torch_version": str(torch.__version__),
    }

    print("=" * 65)
    print("PHASE II - FROZEN FEATURE CACHING")
    print("=" * 65)

    print("Device:", device)
    print("Feature dimension:", FEATURE_DIM)
    print("Training: DISABLED")

    results = {}

    for split in ("train", "validation"):

        loader = create_four_class_dataloader(
            manifest_path=DEFAULT_MANIFEST,
            data_root=DEFAULT_DATA_ROOT,
            split=split,
            batch_size=BATCH_SIZE,
            shuffle=False,
            seed=SEED,
        )

        payload = cache_split(
            model, loader, device, split
        )

        payload["metadata"] = metadata

        verify_cache(payload, metadata, split)

        results[split] = payload

    train_groups = {
        row["scene_group_id"]
        for row in results["train"]["samples"]
    }

    val_groups = {
        row["scene_group_id"]
        for row in results["validation"]["samples"]
    }

    if train_groups & val_groups:
        raise RuntimeError("Scene leakage detected.")

    if backbone_fingerprint(model) != backbone_hash:
        raise RuntimeError("Frozen backbone changed.")

    if sha256_file(DEFAULT_SOURCE_CHECKPOINT) != source_hash:
        raise RuntimeError("Source checkpoint changed.")

    if sha256_file(DEFAULT_MANIFEST) != metadata["manifest_sha256"]:
        raise RuntimeError("Manifest changed during caching.")

    OUTPUT.mkdir(parents=True, exist_ok=False)

    report = {
        "status": "cache_verified",
        "metadata": metadata,
        "device": str(device),
        "training_performed": False,
        "test_split_used": False,
        "splits": {},
    }

    for split, payload in results.items():

        destination = OUTPUT / f"{split}.pt"

        atomic_save_checkpoint(destination, payload)

        reloaded = torch.load(
            destination,
            map_location="cpu",
            weights_only=True,
        )

        verify_cache(reloaded, metadata, split)

        if not torch.equal(
            payload["features"],
            reloaded["features"],
        ):
            raise RuntimeError("Saved features changed.")

        counts = torch.bincount(
            payload["labels"],
            minlength=4,
        )

        summary = {
            "feature_shape": list(payload["features"].shape),
            "label_shape": list(payload["labels"].shape),
            "class_counts": {
                name: int(counts[index])
                for index, name in enumerate(CLASS_NAMES)
            },
            "elapsed_seconds": payload["elapsed_seconds"],
            "maximum_logit_error": payload["maximum_logit_error"],
            "file_size_mib": destination.stat().st_size / 1024**2,
            "cache_sha256": sha256_file(destination),
        }

        report["splits"][split] = summary

        print(f"\n{split.upper()} CACHE")

        print("Features:", summary["feature_shape"])
        print("Labels:", summary["label_shape"])
        print("Class counts:", summary["class_counts"])
        print("Maximum logit error:", summary["maximum_logit_error"])
        print("Elapsed seconds:", summary["elapsed_seconds"])
        print("File size MiB:", summary["file_size_mib"])

    if device.type == "cuda":

        report["peak_gpu_allocated_mib"] = (
            torch.cuda.max_memory_allocated() / 1024**2
        )

    write_json(
        OUTPUT / "cache_report.json",
        report,
    )

    print("\n[PASS] Cached features verified.")
    print("[PASS] No cross-split scene overlap.")
    print("[PASS] Source checkpoint unchanged.")
    print("Output directory:", OUTPUT)
    print("No model training performed.")


if __name__ == "__main__":
    main()