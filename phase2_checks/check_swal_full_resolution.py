
"""Full-resolution pretrained SWAL restoration evaluation."""

import argparse
import json
import time

from datetime import datetime
from pathlib import Path

import numpy as np
import torch

from PIL import Image, ImageOps

from torchvision.transforms.functional import (
    to_tensor,
    to_pil_image,
)

from skimage.metrics import (
    peak_signal_noise_ratio,
    structural_similarity,
)

from vision.deraining.swal_compat import (
    load_swal_model,
    forward_restoration,
    sha256_file,
)


OUTPUT_ROOT = Path(
    "outputs/swal_full_resolution"
)


def read_rgb(path):

    with Image.open(path) as source:

        return ImageOps.exif_transpose(
            source
        ).convert("RGB")


def synchronize(device):

    if device.type == "cuda":

        torch.cuda.synchronize(device)


def memory_report(device):

    if device.type != "cuda":

        return {}

    return {
        "peak_gpu_allocated_mib": (
            torch.cuda.max_memory_allocated(device)
            / 1024**2
        ),

        "peak_gpu_reserved_mib": (
            torch.cuda.max_memory_reserved(device)
            / 1024**2
        ),
    }


def calculate_metrics(image, reference):

    if image.size != reference.size:

        raise ValueError(
            "Image and clean reference dimensions differ."
        )

    image_array = np.asarray(
        image,
        dtype=np.float64,
    )

    reference_array = np.asarray(
        reference,
        dtype=np.float64,
    )

    identical = np.array_equal(
        image_array,
        reference_array,
    )

    if identical:

        psnr = None

    else:

        psnr = float(
            peak_signal_noise_ratio(
                reference_array,
                image_array,
                data_range=255,
            )
        )

    ssim = float(
        structural_similarity(
            reference_array,
            image_array,
            data_range=255,
            channel_axis=2,
        )
    )

    return {
        "psnr_db": psnr,

        "psnr_infinite": identical,

        "ssim": ssim,
    }


def create_comparison(
    original,
    restored,
    reference=None,
):

    images = [
        original,
        restored,
    ]

    if reference is not None:

        images.append(reference)

    width, height = original.size

    comparison = Image.new(
        "RGB",
        (width * len(images), height),
    )

    for index, image in enumerate(images):

        comparison.paste(
            image,
            (index * width, 0),
        )

    return comparison


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--checkpoint",
        type=Path,
        required=True,
    )

    parser.add_argument(
        "--image",
        type=Path,
        required=True,
    )

    parser.add_argument(
        "--reference",
        type=Path,
        default=None,
    )

    parser.add_argument(
        "--device",
        choices=("cpu", "cuda"),
        default="cuda",
    )

    parser.add_argument(
        "--max-side",
        type=int,
        default=None,
    )

    parser.add_argument(
        "--max-megapixels",
        type=float,
        default=2.2,
    )

    args = parser.parse_args()

    device = torch.device(args.device)

    if (
        device.type == "cuda"
        and not torch.cuda.is_available()
    ):

        raise RuntimeError("CUDA unavailable.")

    if args.max_megapixels <= 0:

        raise ValueError(
            "Invalid megapixel limit."
        )

    if (
        args.max_side is not None
        and args.max_side < 32
    ):

        raise ValueError(
            "Maximum side must be at least 32."
        )

    torch.manual_seed(42)

    torch.backends.cudnn.benchmark = False

    image = read_rgb(args.image)

    original_size = image.size

    reference = None

    if args.reference is not None:

        reference = read_rgb(args.reference)

        if reference.size != image.size:

            raise ValueError(
                "Original and reference sizes differ."
            )

    # Optional controlled resizing.
    # Apply identical resizing to the clean reference.

    if (
        args.max_side is not None
        and max(image.size) > args.max_side
    ):

        image.thumbnail(
            (args.max_side, args.max_side),
            Image.Resampling.LANCZOS,
        )

        if reference is not None:

            reference = reference.resize(
                image.size,
                Image.Resampling.LANCZOS,
            )

    width, height = image.size

    padded_width = (
        (width + 31) // 32
    ) * 32

    padded_height = (
        (height + 31) // 32
    ) * 32

    megapixels = (
        padded_width * padded_height
    ) / 1_000_000

    if megapixels > args.max_megapixels:

        raise ValueError(
            f"Padded resolution requires "
            f"{megapixels:.2f} megapixels. "
            "Use --max-side to begin with "
            "a smaller resolution."
        )

    output = OUTPUT_ROOT / datetime.now().strftime(
        "%Y%m%d_%H%M%S_%f"
    )

    output.mkdir(
        parents=True,
        exist_ok=False,
    )

    checkpoint_hash = sha256_file(
        args.checkpoint
    )

    report = {
        "status": "in_progress",

        "architecture": "SWAL",

        "checkpoint": str(
            args.checkpoint.resolve()
        ),

        "checkpoint_sha256": checkpoint_hash,

        "image": str(args.image.resolve()),

        "reference": (
            str(args.reference.resolve())
            if args.reference is not None
            else None
        ),

        "device": str(device),

        "original_size": list(original_size),

        "processed_size": list(image.size),

        "padded_size": [
            padded_width,
            padded_height,
        ],

        "full_resolution_processed": (
            image.size == original_size
        ),

        "megapixels": megapixels,

        "pretrained_weights_loaded": False,

        "training_performed": False,

        "tiled_inference": False,
    }

    print("=" * 65)

    print(
        "PHASE II - SWAL DIRECT IMAGE RESTORATION"
    )

    print("=" * 65)

    print("Device:", device)

    print("Original size:", original_size)

    print("Processed size:", image.size)

    print(
        "Padded size:",
        (padded_width, padded_height),
    )

    print("Checkpoint:", args.checkpoint)

    print("Training: DISABLED")

    print("Tiling: DISABLED")

    try:

        if device.type == "cuda":

            torch.cuda.empty_cache()

            free, total = torch.cuda.mem_get_info(
                device
            )

            report["initial_free_gpu_mib"] = (
                free / 1024**2
            )

            report["total_gpu_mib"] = (
                total / 1024**2
            )

            torch.cuda.reset_peak_memory_stats(
                device
            )

        start = time.perf_counter()

        model = load_swal_model(
            checkpoint_path=args.checkpoint,
            device=device,
        )

        synchronize(device)

        report["model_load_seconds"] = (
            time.perf_counter() - start
        )

        report["pretrained_weights_loaded"] = True

        print(
            "[PASS] Strict pretrained checkpoint loading."
        )

        tensor = to_tensor(
            image
        ).unsqueeze(0).to(device)

        synchronize(device)

        start = time.perf_counter()

        restored = forward_restoration(
            model,
            tensor,
        )

        synchronize(device)

        report["inference_seconds"] = (
            time.perf_counter() - start
        )

        restored_image = to_pil_image(
            restored[0].cpu()
        )

        if restored_image.size != image.size:

            raise RuntimeError(
                "Restored image size mismatch."
            )

        report["restored_size"] = list(
            restored_image.size
        )

        report.update(
            memory_report(device)
        )

        image.save(
            output / "original.png"
        )

        restored_image.save(
            output / "restored.png"
        )

        if reference is not None:

            reference.save(
                output / "reference.png"
            )

            original_metrics = calculate_metrics(
                image,
                reference,
            )

            restored_metrics = calculate_metrics(
                restored_image,
                reference,
            )

            original_psnr = (
                original_metrics["psnr_db"]
            )

            restored_psnr = (
                restored_metrics["psnr_db"]
            )

            report["reference_metrics"] = {
                "original": original_metrics,

                "restored": restored_metrics,

                "psnr_improvement_db": (
                    restored_psnr - original_psnr

                    if (
                        original_psnr is not None
                        and restored_psnr is not None
                    )

                    else None
                ),

                "ssim_improvement": (
                    restored_metrics["ssim"]
                    - original_metrics["ssim"]
                ),
            }

        else:

            report["reference_metrics"] = None

        original_array = np.asarray(
            image,
            dtype=np.float64,
        )

        restored_array = np.asarray(
            restored_image,
            dtype=np.float64,
        )

        report["input_output_difference"] = {
            "mean_absolute_pixel_difference": float(
                np.abs(
                    original_array
                    - restored_array
                ).mean()
            ),

            "note": (
                "Measures image modification, "
                "not restoration quality."
            ),
        }

        comparison = create_comparison(
            image,
            restored_image,
            reference,
        )

        comparison.save(
            output / "comparison.png"
        )

        report["status"] = "completed"

        print(
            "[PASS] Direct restoration completed."
        )

    except torch.OutOfMemoryError as error:

        report["status"] = "out_of_memory"

        report["error"] = str(error)

        report.update(
            memory_report(device)
        )

        print(
            "[STOP] Insufficient GPU memory. "
            "Use a smaller --max-side value."
        )

    except Exception as error:

        report["status"] = "failed"

        report["error"] = str(error)

        raise

    finally:

        if (
            sha256_file(args.checkpoint)
            != checkpoint_hash
        ):

            report["status"] = "integrity_failure"

        report["checkpoint_preserved"] = (
            sha256_file(args.checkpoint)
            == checkpoint_hash
        )

        report_path = output / "restoration_report.json"

        report_path.write_text(
            json.dumps(
                report,
                indent=2,
                allow_nan=False,
            ),

            encoding="utf-8",
        )

        print(
            json.dumps(
                report,
                indent=2,
            )
        )

        print("\nOutput directory:", output)

    if report["status"] != "completed":

        raise SystemExit(1)


if __name__ == "__main__":

    main()
