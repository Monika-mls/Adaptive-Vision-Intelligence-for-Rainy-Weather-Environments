
"""Controlled comparison of SWAL direct and tiled restoration."""

import argparse
import csv
import gc
import json
import time

from datetime import datetime
from pathlib import Path

import torch

from torchvision.transforms.functional import (
    to_tensor,
    to_pil_image,
)

from vision.deraining.swal_compat import (
    load_swal_model,
    forward_restoration,
    sha256_file,
)

from vision.deraining.swal_tiled import (
    adaptive_restoration,
)

from phase2_checks.check_swal_full_resolution import (
    read_rgb,
    calculate_metrics,
    create_comparison,
)


CHECKPOINT = Path(
    "checkpoints/swal/rain100h_best.pth"
)

EXPECTED_SHA256 = (
    "93bc2d7d8d75c352b168f901a0d0ecf334"
    "c5b88c905b40ce28fe6e3f2d626d1c"
)

CONFIRMATION_CSV = Path(
    "outputs/swal_medium_confirmation/"
    "20261203_191208_223170/"
    "per_image_results.csv"
)

OUTPUT_ROOT = Path(
    "outputs/swal_tiling_comparison"
)

TILE_CONFIGS = (
    (512, 128),
    (768, 192),
    (1024, 256),
)


def synchronize(device):

    if device.type == "cuda":
        torch.cuda.synchronize(device)


def load_scene(scene_id):

    with CONFIRMATION_CSV.open(
        encoding="utf-8-sig",
        newline="",
    ) as file:

        rows = list(csv.DictReader(file))

    matches = [
        row for row in rows
        if row["scene_group_id"] == scene_id
    ]

    if len(matches) != 1:

        raise RuntimeError(
            f"Expected one matching scene: {scene_id}"
        )

    return matches[0]


def evaluate_configuration(
    model,
    tensor,
    image,
    reference,
    baseline,
    device,
    name,
    output_dir,
    tile_size=None,
    overlap=None,
):

    gc.collect()

    if device.type == "cuda":

        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)

    synchronize(device)

    start = time.perf_counter()

    if tile_size is not None:

        restored, metadata = adaptive_restoration(
            model=model,
            images=tensor,
            device=device,
            tile_size=tile_size,
            overlap=overlap,
            force_tiled=True,
        )

    else:

        restored = forward_restoration(
            model,
            tensor.to(device),
        ).cpu()

        metadata = {
            "inference_mode": "direct",
            "tile_count": 1,
            "tile_size": None,
            "tile_overlap": None,
        }

    synchronize(device)

    elapsed = time.perf_counter() - start

    restored_image = to_pil_image(
        restored[0].cpu()
    )

    if restored_image.size != image.size:

        raise RuntimeError(
            "Restoration dimensions changed."
        )

    metrics = calculate_metrics(
        restored_image,
        reference,
    )

    if (
        baseline["psnr_db"] is None
        or metrics["psnr_db"] is None
    ):

        raise RuntimeError(
            "Infinite PSNR requires separate reporting."
        )

    result = {
        "configuration": name,

        "status": "completed",

        "device": str(device),

        "width": image.width,
        "height": image.height,

        "original_psnr": baseline["psnr_db"],

        "restored_psnr": metrics["psnr_db"],

        "delta_psnr": (
            metrics["psnr_db"]
            - baseline["psnr_db"]
        ),

        "original_ssim": baseline["ssim"],

        "restored_ssim": metrics["ssim"],

        "delta_ssim": (
            metrics["ssim"]
            - baseline["ssim"]
        ),

        "inference_seconds": elapsed,

        "peak_gpu_allocated_mib": (
            torch.cuda.max_memory_allocated(device)
            / 1024**2
            if device.type == "cuda"
            else None
        ),

        "peak_gpu_reserved_mib": (
            torch.cuda.max_memory_reserved(device)
            / 1024**2
            if device.type == "cuda"
            else None
        ),

        **metadata,
    }

    restored_image.save(
        output_dir / f"{name}_restored.png"
    )

    create_comparison(
        image,
        restored_image,
        reference,
    ).save(
        output_dir / f"{name}_comparison.png"
    )

    return result


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--scene",
        default="RealRain-1k:5",
    )

    parser.add_argument(
        "--direct-cpu",
        action="store_true",
    )

    parser.add_argument(
        "--direct-cuda",
        action="store_true",
    )

    args = parser.parse_args()

    if args.direct_cpu and args.direct_cuda:

        raise ValueError(
            "Select only one direct inference mode."
        )

    torch.manual_seed(42)

    torch.backends.cudnn.benchmark = False

    source_row = load_scene(args.scene)

    image = read_rgb(source_row["image_path"])

    reference = read_rgb(
        source_row["reference_path"]
    )

    if image.size != reference.size:

        raise RuntimeError(
            "Image and reference sizes differ."
        )

    baseline = calculate_metrics(
        image,
        reference,
    )

    tensor = to_tensor(
        image
    ).unsqueeze(0)

    device = torch.device(
        "cpu" if args.direct_cpu else "cuda"
    )

    if (
        device.type == "cuda"
        and not torch.cuda.is_available()
    ):

        raise RuntimeError("CUDA unavailable.")

    if args.direct_cuda:

        height, width = tensor.shape[-2:]

        padded_height = ((height + 31) // 32) * 32
        padded_width = ((width + 31) // 32) * 32

        padded_mp = (
            padded_height * padded_width
            / 1_000_000
        )

        if padded_mp > 2.2:

            raise RuntimeError(
                "Direct CUDA size guard exceeded. "
                "Use --direct-cpu for this scene."
            )

    output = OUTPUT_ROOT / datetime.now().strftime(
        "%Y%m%d_%H%M%S_%f"
    )

    output.mkdir(
        parents=True,
        exist_ok=False,
    )

    print("=" * 65)
    print("SWAL CONTROLLED TILING COMPARISON")
    print("=" * 65)

    print("Scene:", args.scene)
    print("Resolution:", image.size)
    print("Device:", device)
    print("Original metrics:", baseline)
    print("Training: DISABLED")

    model = load_swal_model(
        CHECKPOINT,
        device=device,
        expected_sha256=EXPECTED_SHA256,
    )

    # Warm-up before measured configurations.

    forward_restoration(
        model,
        torch.rand(
            1, 3, 128, 128,
            device=device,
        ),
    )

    synchronize(device)

    results = []

    if args.direct_cpu:

        configurations = [
            ("direct_cpu", None, None)
        ]

    elif args.direct_cuda:

        configurations = [
            ("direct_cuda", None, None)
        ]

    else:

        configurations = [
            (f"tile_{size}_{overlap}", size, overlap)
            for size, overlap in TILE_CONFIGS
        ]

    for name, tile_size, overlap in configurations:

        print(
            f"\nCONFIGURATION: {name}",
            flush=True,
        )

        try:

            result = evaluate_configuration(
                model=model,
                tensor=tensor,
                image=image,
                reference=reference,
                baseline=baseline,
                device=device,
                name=name,
                output_dir=output,
                tile_size=tile_size,
                overlap=overlap,
            )

        except torch.OutOfMemoryError as error:

            result = {
                "configuration": name,
                "status": "out_of_memory",
                "error": str(error),
            }

        results.append(result)

        print(
            json.dumps(result, indent=2)
        )

        report = {
            "scene": args.scene,

            "checkpoint": str(CHECKPOINT),

            "checkpoint_sha256": sha256_file(
                CHECKPOINT
            ),

            "source_image": source_row["image_path"],

            "reference_image":
                source_row["reference_path"],

            "original_metrics": baseline,

            "original_resolution": list(image.size),

            "training_performed": False,

            "results": results,
        }

        (output / "comparison_report.json").write_text(
            json.dumps(
                report,
                indent=2,
                allow_nan=False,
            ),
            encoding="utf-8",
        )

        gc.collect()

        if device.type == "cuda":

            torch.cuda.empty_cache()

        # Do not try a larger tile after OOM.

        if result["status"] != "completed":

            print("Stopping larger configurations.")
            break

    if sha256_file(CHECKPOINT) != EXPECTED_SHA256:

        raise RuntimeError(
            "Checkpoint integrity verification failed."
        )

    print("\nOutput directory:", output)
    print("[PASS] Checkpoint preserved.")

    if any(
        row["status"] != "completed"
        for row in results
    ):

        raise SystemExit(1)

    print("[PASS] Requested comparison completed.")


if __name__ == "__main__":
    main()
