
"""Pretrained SWAL inference and hardware feasibility checks."""

import argparse
import json
import time

from datetime import datetime
from pathlib import Path

import torch

from PIL import Image, ImageOps

from torchvision.transforms.functional import (
    to_tensor,
    to_pil_image,
)

from vision.deraining.swal_compat import (
    repository_information,
    verify_wavelet_file,
    load_swal_model,
    forward_restoration,
    parameter_summary,
    sha256_file,
)


OUTPUT_ROOT = Path(
    "outputs/swal_inference"
)


def synchronize(device):

    if device.type == "cuda":

        torch.cuda.synchronize(
            device
        )


def reset_memory(device):

    if device.type == "cuda":

        torch.cuda.empty_cache()

        torch.cuda.reset_peak_memory_stats(
            device
        )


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


def benchmark(
    model,
    device,
    height,
    width,
    runs,
):

    reset_memory(device)

    images = torch.rand(
        1, 3, height, width,

        device=device,
    )

    # Warm-up outside the measured runs.

    forward_restoration(
        model,
        images,
    )

    synchronize(device)

    durations = []

    for _ in range(runs):

        synchronize(device)

        start = time.perf_counter()

        restored = forward_restoration(
            model,
            images,
        )

        synchronize(device)

        durations.append(
            time.perf_counter() - start
        )

    mean_seconds = (
        sum(durations) / len(durations)
    )

    if restored.shape != images.shape:

        raise RuntimeError(
            "Original dimensions not preserved."
        )

    return {
        "status": "passed",

        "input_shape": list(images.shape),

        "output_shape": list(restored.shape),

        "output_device": str(restored.device),

        "minimum_output": float(restored.min()),

        "maximum_output": float(restored.max()),

        "mean_seconds": mean_seconds,

        "mean_milliseconds":
            mean_seconds * 1000,

        "minimum_seconds":
            min(durations),

        "maximum_seconds":
            max(durations),

        "runs": runs,

        **memory_report(device),
    }


def restore_sample(
    model,
    image_path,
    output,
    device,
    crop_size,
):

    image_path = Path(image_path)

    with Image.open(image_path) as source:

        image = ImageOps.exif_transpose(
            source
        ).convert("RGB")

    original_size = image.size

    # Initial real-image preflight uses a crop.
    # Full-resolution restoration comes later.

    width, height = image.size

    crop_width = min(
        crop_size,
        width,
    )

    crop_height = min(
        crop_size,
        height,
    )

    left = (
        width - crop_width
    ) // 2

    top = (
        height - crop_height
    ) // 2

    image = image.crop(
        (
            left,
            top,
            left + crop_width,
            top + crop_height,
        )
    )

    image.save(
        output / "sample_input.png"
    )

    reset_memory(device)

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

    elapsed = (
        time.perf_counter() - start
    )

    restored_image = to_pil_image(
        restored[0].cpu()
    )

    restored_image.save(
        output / "sample_restored.png"
    )

    comparison = Image.new(
        "RGB",

        (
            image.width * 2,
            image.height,
        ),
    )

    comparison.paste(
        image,
        (0, 0),
    )

    comparison.paste(
        restored_image,
        (image.width, 0),
    )

    comparison.save(
        output / "sample_comparison.png"
    )

    return {
        "status": "passed",

        "source_image": str(image_path),

        "original_size": list(original_size),

        "processed_crop_size": list(image.size),

        "restored_size": list(restored_image.size),

        "full_resolution_processed":
            image.size == original_size,

        "inference_seconds": elapsed,

        "input_file": "sample_input.png",

        "output_file": "sample_restored.png",

        "comparison_file":
            "sample_comparison.png",

        "reference_metrics_computed": False,

        **memory_report(device),
    }


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--checkpoint",

        type=Path,

        required=True,
    )

    parser.add_argument(
        "--expected-sha256",

        default=None,
    )

    parser.add_argument(
        "--device",

        choices=("cpu", "cuda"),

        default="cpu",
    )

    parser.add_argument(
        "--sizes",

        type=int,

        nargs="+",

        default=[32, 64],
    )

    parser.add_argument(
        "--runs",

        type=int,

        default=1,
    )

    parser.add_argument(
        "--image",

        type=Path,

        default=None,
    )

    parser.add_argument(
        "--crop-size",

        type=int,

        default=128,
    )

    args = parser.parse_args()

    if args.runs < 1:

        raise ValueError(
            "At least one run is required."
        )

    if any(
        size < 32
        or size > 512
        or size % 32

        for size in args.sizes
    ):

        raise ValueError(
            "Benchmark sizes must be multiples "
            "of 32 between 32 and 512."
        )

    if not 32 <= args.crop_size <= 512:

        raise ValueError(
            "Use a crop size between 32 and 512."
        )

    device = torch.device(
        args.device
    )

    if (
        device.type == "cuda"
        and not torch.cuda.is_available()
    ):

        raise RuntimeError(
            "CUDA unavailable."
        )

    if args.image is not None:

        if not args.image.is_file():

            raise FileNotFoundError(
                args.image
            )

    torch.manual_seed(42)

    torch.backends.cudnn.benchmark = False

    repo_info = repository_information()

    wavelet_info = verify_wavelet_file()

    checkpoint_hash = sha256_file(
        args.checkpoint
    )

    report = {
        "status": "in_progress",

        "architecture": "SWAL Generator",

        "ngf": 16,

        "device": str(device),

        "repository": repo_info,

        "wavelet": wavelet_info,

        "checkpoint": str(
            args.checkpoint.resolve()
        ),

        "checkpoint_sha256": checkpoint_hash,

        "pretrained_weights_loaded": False,

        "training_performed": False,

        "forward_benchmarks": {},
    }

    print("=" * 65)

    print("PHASE II - SWAL PRETRAINED INFERENCE")

    print("=" * 65)

    print("Device:", device)

    print("Repository commit:", repo_info["commit"])

    print("Checkpoint:", args.checkpoint)

    print("SHA256:", checkpoint_hash)

    print("Wavelet filters:", wavelet_info["rec2_shape"])

    print("Generator configuration: ngf=16")

    print("Discriminator: NOT LOADED")

    print("Training: DISABLED")

    if device.type == "cuda":

        report["gpu"] = (
            torch.cuda.get_device_name(device)
        )

        free, total = torch.cuda.mem_get_info(
            device
        )

        report["initial_free_gpu_mib"] = (
            free / 1024**2
        )

        report["total_gpu_mib"] = (
            total / 1024**2
        )

    reset_memory(device)

    start = time.perf_counter()

    model = load_swal_model(
        checkpoint_path=args.checkpoint,

        device=device,

        ngf=16,

        expected_sha256=args.expected_sha256,
    )

    synchronize(device)

    report["model_load_seconds"] = (
        time.perf_counter() - start
    )

    report["pretrained_weights_loaded"] = True

    report["parameters"] = (
        parameter_summary(model)
    )

    report["model_loading_memory"] = (
        memory_report(device)
    )

    print("\n[PASS] Strict checkpoint loading.")

    print("[PASS] Wavelet filters initialized.")

    print("[PASS] Generator in evaluation mode.")

    print(
        json.dumps(
            report["parameters"],
            indent=2,
        )
    )

    output = OUTPUT_ROOT / datetime.now().strftime(
        "%Y%m%d_%H%M%S_%f"
    )

    output.mkdir(
        parents=True,
        exist_ok=False,
    )

    def save_report():

        (output / "inference_report.json").write_text(
            json.dumps(report, indent=2),

            encoding="utf-8",
        )

    try:

        for size in args.sizes:

            print(
                f"\nBENCHMARK: {size} x {size}",
                flush=True,
            )

            result = benchmark(
                model,

                device,

                height=size,

                width=size,

                runs=args.runs,
            )

            report["forward_benchmarks"][
                str(size)
            ] = result

            print(
                json.dumps(
                    result,
                    indent=2,
                )
            )

            save_report()

        # Verify padding and cropping using
        # dimensions not divisible by 32.

        print("\nODD-DIMENSION CHECK")

        report["odd_dimension_check"] = benchmark(
            model,

            device,

            height=63,

            width=65,

            runs=1,
        )

        print(
            json.dumps(
                report["odd_dimension_check"],
                indent=2,
            )
        )

        if args.image is not None:

            print("\nREAL-IMAGE RESTORATION CHECK")

            report["sample"] = restore_sample(
                model,

                args.image,

                output,

                device,

                args.crop_size,
            )

            print(
                json.dumps(
                    report["sample"],
                    indent=2,
                )
            )

        else:

            report["sample"] = {
                "status": "not_requested"
            }

        report["status"] = "completed"

    except torch.OutOfMemoryError as error:

        report["status"] = "out_of_memory"

        report["error"] = str(error)

        print(
            "\n[STOP] Insufficient GPU memory "
            "for the requested benchmark."
        )

    except Exception as error:

        report["status"] = "failed"

        report["error"] = str(error)

        raise

    finally:

        if sha256_file(args.checkpoint) != checkpoint_hash:

            report["status"] = "integrity_failure"

            save_report()

            raise RuntimeError(
                "Checkpoint changed."
            )

        final_repo = repository_information()

        if final_repo != repo_info:

            report["status"] = "integrity_failure"

            save_report()

            raise RuntimeError(
                "Upstream source or wavelet filters changed."
            )

        report["source_files_preserved"] = True

        report["limitations"] = [
            "Random tensors are used for hardware benchmarks.",
            "Real-image preflight processes a bounded center crop.",
            "Restoration quality is not established by shape checks.",
            "Checkpoint provenance must be documented separately.",
            "No reference-based quality metrics are computed.",
            "No model training performed.",
        ]

        save_report()

        print(
            "\nReport:",
            output / "inference_report.json",
        )

    if report["status"] == "completed":

        print("\n[PASS] Pretrained inference completed.")

        print("[PASS] Original dimensions preserved.")

        print("[PASS] Source files preserved.")

    print("No model training performed.")


if __name__ == "__main__":

    main()
