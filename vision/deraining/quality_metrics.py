
"""
PSNR and SSIM evaluation for restored images.

Requires a matching clean reference image.
Compares both rainy and restored images against
the same reference at the restored resolution.
"""

import math
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps
from skimage.metrics import structural_similarity


def load_rgb(path):
    with Image.open(path) as image:
        return ImageOps.exif_transpose(image).convert("RGB")


def calculate_quality(input_path, output_path, clean_path):
    rainy = load_rgb(input_path)
    restored = load_rgb(output_path)
    clean = load_rgb(clean_path)

    if rainy.size != clean.size:
        raise ValueError(
            "The clean reference must have the same "
            "dimensions as the original rainy image."
        )

    # All three images must have identical dimensions.
    # This matters because PReNet may resize its output.
    target_size = restored.size

    rainy = rainy.resize(
        target_size, Image.Resampling.LANCZOS
    )
    clean = clean.resize(
        target_size, Image.Resampling.LANCZOS
    )

    def array(image):
        return np.asarray(
            image, dtype=np.float32
        ) / 255.0

    rainy = array(rainy)
    restored = array(restored)
    clean = array(clean)

    def psnr(prediction):
        mse = float(
            np.mean(
                (prediction - clean) ** 2
            )
        )

        if mse == 0:
            return None

        return -10.0 * math.log10(mse)

    def ssim(prediction):
        return float(
            structural_similarity(
                clean,
                prediction,
                data_range=1.0,
                channel_axis=2,
            )
        )

    rainy_psnr = psnr(rainy)
    restored_psnr = psnr(restored)

    rainy_ssim = ssim(rainy)
    restored_ssim = ssim(restored)

    psnr_gain = (
        restored_psnr - rainy_psnr
        if restored_psnr is not None
        and rainy_psnr is not None
        else None
    )

    ssim_gain = restored_ssim - rainy_ssim

    return {
        "available": True,
        "reference_used": True,
        "evaluation_resolution": list(target_size),
        "rainy_psnr": (
            round(rainy_psnr, 4)
            if rainy_psnr is not None else None
        ),
        "restored_psnr": (
            round(restored_psnr, 4)
            if restored_psnr is not None else None
        ),
        "psnr_gain": (
            round(psnr_gain, 4)
            if psnr_gain is not None else None
        ),
        "rainy_ssim": round(rainy_ssim, 4),
        "restored_ssim": round(restored_ssim, 4),
        "ssim_gain": round(ssim_gain, 4),
    }
