
"""Integration check for the pretrained SWAL adapter."""

import argparse
import json

from datetime import datetime
from pathlib import Path

from PIL import Image

from vision.deraining.swal_adapter import (
    SWALRestorer,
)

from phase2_checks.check_swal_full_resolution import (
    read_rgb,
    calculate_metrics,
    create_comparison,
)


OUTPUT_ROOT = Path(
    "outputs/swal_adapter_checks"
)


def main():

    parser = argparse.ArgumentParser()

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
        "--force-tiled",
        action="store_true",
    )

    args = parser.parse_args()

    image = read_rgb(args.image)

    reference = None

    if args.reference is not None:

        reference = read_rgb(args.reference)

        if reference.size != image.size:

            raise ValueError(
                "Reference dimensions differ."
            )

    output = OUTPUT_ROOT / datetime.now().strftime(
        "%Y%m%d_%H%M%S_%f"
    )

    output.mkdir(
        parents=True,
        exist_ok=False,
    )

    restorer = SWALRestorer(
        device=args.device
    )

    print("=" * 65)
    print("PHASE II - SWAL ADAPTER CHECK")
    print("=" * 65)

    print("Input:", args.image)

    print("Original resolution:", image.size)

    print("Device:", args.device)

    print("Force tiled:", args.force_tiled)

    print("Training: DISABLED")

    print(
        "Model loaded initially:",
        restorer.is_loaded,
    )

    try:

        result = restorer.restore(
            image,
            force_tiled=args.force_tiled,
        )

        restored = result["image"]

        metadata = result["metadata"]

        assert isinstance(
            restored,
            Image.Image,
        )

        assert restored.size == image.size

        assert restorer.is_loaded

        image.save(
            output / "original.png"
        )

        restored.save(
            output / "restored.png"
        )

        report = {
            "status": "completed",

            "source_image": str(
                args.image.resolve()
            ),

            "metadata": metadata,

            "reference_metrics": None,
        }

        if reference is not None:

            reference.save(
                output / "reference.png"
            )

            baseline = calculate_metrics(
                image,
                reference,
            )

            restored_metrics = calculate_metrics(
                restored,
                reference,
            )

            report["reference_metrics"] = {
                "original": baseline,

                "restored": restored_metrics,

                "delta_psnr": (
                    restored_metrics["psnr_db"]
                    - baseline["psnr_db"]

                    if (
                        restored_metrics["psnr_db"]
                        is not None

                        and baseline["psnr_db"]
                        is not None
                    )

                    else None
                ),

                "delta_ssim": (
                    restored_metrics["ssim"]
                    - baseline["ssim"]
                ),
            }

        create_comparison(
            image,
            restored,
            reference,
        ).save(
            output / "comparison.png"
        )

    finally:

        restorer.unload()

    assert not restorer.is_loaded

    report["model_unloaded"] = True

    (output / "adapter_report.json").write_text(
        json.dumps(
            report,
            indent=2,
            allow_nan=False,
        ),
        encoding="utf-8",
    )

    print(
        json.dumps(report, indent=2)
    )

    print("[PASS] Restoration completed.")

    print("[PASS] Original resolution preserved.")

    print("[PASS] Model unloaded.")

    print("Output:", output)


if __name__ == "__main__":
    main()
