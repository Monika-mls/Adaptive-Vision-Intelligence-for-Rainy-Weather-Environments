"""Cache E3 fine-tuned backbone features for hierarchical learning."""

import argparse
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

from vision.severity_phase2.cache_features import (
    backbone_fingerprint,
    cache_split,
    verify_cache,
)

from vision.severity_phase2.train import (
    set_seed,
    atomic_save_checkpoint,
    write_json,
)


SOURCE = Path(
    "checkpoints/severity_phase2/"
    "finetune_run_01/best.pt"
)

OUTPUT = Path(
    "outputs/severity_phase2/"
    "feature_cache/finetuned_v1"
)

EXPECTED_SOURCE_HASH = (
    "91b17fc7de908e1eb457918154f0158a"
    "7a6bfaaae7e7b02937d729b02f85ef42"
)

EXPECTED_COUNTS = {
    "train": [774, 782, 762, 782],
    "validation": [110, 110, 110, 110],
}

FEATURE_DIM = 576
SEED = 42


def load_finetuned_model(device):

    if not SOURCE.is_file():
        raise FileNotFoundError(SOURCE)

    if sha256_file(SOURCE) != EXPECTED_SOURCE_HASH:

        raise RuntimeError(
            "E3 checkpoint fingerprint mismatch."
        )

    checkpoint = torch.load(
        SOURCE,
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

        "experiment_type":
            "phase2_selective_finetuning",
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

    # Freeze the newly fine-tuned backbone.
    # We are only extracting features in this stage.

    for parameter in model.parameters():

        parameter.requires_grad_(False)

    model.backbone_frozen = True

    model = model.to(device).eval()

    return model, checkpoint


def main():

    parser = argparse.ArgumentParser()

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

    args = parser.parse_args()

    if args.batch_size < 1:
        raise ValueError("Invalid batch size.")

    device = torch.device(args.device)

    if (
        device.type == "cuda"
        and not torch.cuda.is_available()
    ):
        raise RuntimeError("CUDA unavailable.")

    if OUTPUT.exists():

        raise FileExistsError(
            f"Cache directory already exists: {OUTPUT}"
        )

    protected_files = {
        SOURCE: sha256_file(SOURCE),

        DEFAULT_MANIFEST:
            sha256_file(DEFAULT_MANIFEST),

        DEFAULT_SOURCE_CHECKPOINT:
            sha256_file(DEFAULT_SOURCE_CHECKPOINT),
    }

    set_seed(SEED)

    if device.type == "cuda":

        torch.cuda.reset_peak_memory_stats()

    model, checkpoint = load_finetuned_model(
        device
    )

    backbone_hash = backbone_fingerprint(
        model
    )

    metadata = {
        "architecture": "mobilenet_v3_small",

        "preprocessing": "IMAGENET1K_V1",

        "feature_dim": FEATURE_DIM,

        "classes": list(CLASS_NAMES),

        "class_to_index": CLASS_TO_INDEX,

        "manifest_sha256":
            protected_files[DEFAULT_MANIFEST],

        "source_checkpoint_sha256":
            protected_files[DEFAULT_SOURCE_CHECKPOINT],

        "parent_checkpoint_sha256":
            protected_files[SOURCE],

        "parent_checkpoint": str(SOURCE),

        "parent_epoch": checkpoint["epoch"],

        "backbone_sha256": backbone_hash,

        "batch_size": args.batch_size,

        "torch_version": str(torch.__version__),

        "cache_type": "finetuned_global",
    }

    print("=" * 65)
    print("PHASE II - E3 FEATURE CACHING")
    print("=" * 65)

    print("Device:", device)

    print("Source checkpoint:", SOURCE)

    print("Source epoch:", checkpoint["epoch"])

    print(
        "Source Macro-F1:",
        checkpoint["best_macro_f1"],
    )

    print("Training: DISABLED")

    start = time.perf_counter()

    caches = {}

    for split in ("train", "validation"):

        loader = create_four_class_dataloader(
            manifest_path=DEFAULT_MANIFEST,

            data_root=DEFAULT_DATA_ROOT,

            split=split,

            batch_size=args.batch_size,

            shuffle=False,

            seed=SEED,
        )

        payload = cache_split(
            model,
            loader,
            device,
            split,
        )

        payload["metadata"] = metadata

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
                f"Unexpected class counts: {split}"
            )

        caches[split] = payload

    train_groups = {
        row["scene_group_id"]

        for row in caches["train"]["samples"]
    }

    validation_groups = {
        row["scene_group_id"]

        for row in caches["validation"]["samples"]
    }

    if train_groups & validation_groups:

        raise RuntimeError(
            "Cross-split scene leakage detected."
        )

    if backbone_fingerprint(model) != backbone_hash:

        raise RuntimeError(
            "Fine-tuned backbone changed."
        )

    for path, original_hash in protected_files.items():

        if sha256_file(path) != original_hash:

            raise RuntimeError(
                f"Protected file changed: {path}"
            )

    OUTPUT.mkdir(
        parents=True,
        exist_ok=False,
    )

    report = {
        "status": "cache_verified",

        "metadata": metadata,

        "device": str(device),

        "source_validation_macro_f1":
            checkpoint["best_macro_f1"],

        "training_performed": False,

        "test_split_used": False,

        "splits": {},
    }

    for split, payload in caches.items():

        path = OUTPUT / f"{split}.pt"

        atomic_save_checkpoint(
            path,
            payload,
        )

        reloaded = torch.load(
            path,
            map_location="cpu",
            weights_only=True,
        )

        verify_cache(
            reloaded,
            metadata,
            split,
        )

        if not torch.equal(
            payload["features"],
            reloaded["features"],
        ):

            raise RuntimeError(
                "Saved feature values changed."
            )

        if not torch.equal(
            payload["labels"],
            reloaded["labels"],
        ):

            raise RuntimeError(
                "Saved labels changed."
            )

        counts = torch.bincount(
            payload["labels"],
            minlength=4,
        )

        report["splits"][split] = {
            "feature_shape":
                list(payload["features"].shape),

            "label_shape":
                list(payload["labels"].shape),

            "class_counts": {
                name: int(counts[index])

                for index, name in enumerate(
                    CLASS_NAMES
                )
            },

            "elapsed_seconds":
                payload["elapsed_seconds"],

            "maximum_logit_error":
                payload["maximum_logit_error"],

            "cache_sha256":
                sha256_file(path),

            "file_size_mib":
                path.stat().st_size / 1024**2,
        }

        print(f"\n{split.upper()} CACHE")

        print(
            "Feature shape:",
            payload["features"].shape,
        )

        print(
            "Class counts:",
            counts.tolist(),
        )

        print(
            "Maximum logit error:",
            payload["maximum_logit_error"],
        )

    if device.type == "cuda":

        report["peak_gpu_allocated_mib"] = (
            torch.cuda.max_memory_allocated()
            / 1024**2
        )

    report["elapsed_seconds"] = (
        time.perf_counter() - start
    )

    write_json(
        OUTPUT / "cache_report.json",
        report,
    )

    print("\n[PASS] Fine-tuned feature cache verified.")

    print("[PASS] Original checkpoints preserved.")

    print("[PASS] No cross-split scene overlap.")

    print("Output directory:", OUTPUT)

    print("No model training performed.")

    print("No test images accessed.")


if __name__ == "__main__":
    main()