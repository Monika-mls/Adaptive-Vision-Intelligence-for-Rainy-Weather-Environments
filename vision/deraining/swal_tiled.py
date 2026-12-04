
"""Memory-efficient direct and tiled SWAL restoration."""

import gc
import math

import torch
import torch.nn.functional as F

from vision.deraining.swal_compat import (
    ALIGNMENT,
    validate_image_tensor,
    pad_to_alignment,
    forward_restoration,
)


DEFAULT_TILE_SIZE = 512
DEFAULT_OVERLAP = 128
DEFAULT_MAX_MEGAPIXELS = 2.2


def validate_tile_config(tile_size, overlap):

    if (
        not isinstance(tile_size, int)
        or tile_size < ALIGNMENT
        or tile_size % ALIGNMENT != 0
    ):
        raise ValueError(
            "Tile size must be a positive multiple of 32."
        )

    if (
        not isinstance(overlap, int)
        or overlap < 0
        or overlap >= tile_size
        or overlap % ALIGNMENT != 0
    ):
        raise ValueError(
            "Overlap must be a multiple of 32 "
            "and smaller than the tile size."
        )


def padded_dimensions(height, width):

    if height < 1 or width < 1:
        raise ValueError("Invalid image dimensions.")

    padded_height = (
        (height + ALIGNMENT - 1)
        // ALIGNMENT
    ) * ALIGNMENT

    padded_width = (
        (width + ALIGNMENT - 1)
        // ALIGNMENT
    ) * ALIGNMENT

    return padded_height, padded_width


def padded_megapixels(height, width):

    padded_height, padded_width = (
        padded_dimensions(height, width)
    )

    return (
        padded_height * padded_width
    ) / 1_000_000


def tile_starts(length, tile_size, overlap):

    validate_tile_config(tile_size, overlap)

    if length < 1 or length % ALIGNMENT != 0:
        raise ValueError(
            "Image dimension must be aligned to 32."
        )

    if length <= tile_size:
        return [0]

    stride = tile_size - overlap

    starts = list(
        range(
            0,
            length - tile_size + 1,
            stride,
        )
    )

    last_start = length - tile_size

    if starts[-1] != last_start:
        starts.append(last_start)

    return starts


def blending_window(height, width):

    """
    Positive separable Hann window.

    The positive floor prevents zero-weight pixels
    at external image boundaries.
    """

    vertical = torch.hann_window(
        height,
        periodic=False,
        dtype=torch.float32,
        device="cpu",
    ).clamp_min(0.01)

    horizontal = torch.hann_window(
        width,
        periodic=False,
        dtype=torch.float32,
        device="cpu",
    ).clamp_min(0.01)

    window = (
        vertical[:, None]
        * horizontal[None, :]
    )

    return window.clamp_min(
        1e-4
    ).unsqueeze(0).unsqueeze(0)


@torch.inference_mode()
def tiled_restoration(
    model,
    images,
    device,
    tile_size=DEFAULT_TILE_SIZE,
    overlap=DEFAULT_OVERLAP,
):

    validate_image_tensor(images)

    validate_tile_config(
        tile_size,
        overlap,
    )

    if images.shape[0] != 1:
        raise ValueError(
            "Tiled restoration supports batch size 1."
        )

    if model.training:
        raise RuntimeError(
            "Restoration model must be in eval mode."
        )

    device = torch.device(device)

    # Keep the complete image and accumulation
    # buffers on CPU to reduce GPU memory usage.

    images = images.detach().to(
        device="cpu",
        dtype=torch.float32,
    )

    padded, original_size = (
        pad_to_alignment(images)
    )

    height, width = padded.shape[-2:]

    y_starts = tile_starts(
        height,
        tile_size,
        overlap,
    )

    x_starts = tile_starts(
        width,
        tile_size,
        overlap,
    )

    accumulator = torch.zeros(
        (1, 3, height, width),
        dtype=torch.float32,
        device="cpu",
    )

    weight_sum = torch.zeros(
        (1, 1, height, width),
        dtype=torch.float32,
        device="cpu",
    )

    actual_tile_height = min(
        height,
        tile_size,
    )

    actual_tile_width = min(
        width,
        tile_size,
    )

    weights = blending_window(
        actual_tile_height,
        actual_tile_width,
    )

    tile_count = 0

    for top in y_starts:

        for left in x_starts:

            bottom = min(
                top + tile_size,
                height,
            )

            right = min(
                left + tile_size,
                width,
            )

            tile = padded[
                :,
                :,
                top:bottom,
                left:right,
            ].contiguous()

            gpu_tile = tile.to(device)

            restored = forward_restoration(
                model,
                gpu_tile,
            )

            # Transfer each prediction back to CPU
            # before processing the next tile.

            restored_cpu = restored.to(
                device="cpu",
                dtype=torch.float32,
            )

            if restored_cpu.shape != tile.shape:
                raise RuntimeError(
                    "Restored tile shape mismatch."
                )

            accumulator[
                :,
                :,
                top:bottom,
                left:right,
            ].add_(
                restored_cpu * weights
            )

            weight_sum[
                :,
                :,
                top:bottom,
                left:right,
            ].add_(weights)

            tile_count += 1

            del gpu_tile
            del restored
            del restored_cpu

    if (weight_sum <= 0).any():
        raise RuntimeError(
            "Some image pixels were not restored."
        )

    accumulator.div_(weight_sum)

    original_height, original_width = (
        original_size
    )

    result = accumulator[
        :,
        :,
        :original_height,
        :original_width,
    ].contiguous()

    if not torch.isfinite(result).all():
        raise RuntimeError(
            "Non-finite reconstructed image."
        )

    metadata = {
        "inference_mode": "tiled",

        "tile_size": tile_size,

        "tile_overlap": overlap,

        "tile_count": tile_count,

        "padded_height": height,

        "padded_width": width,

        "original_resolution_preserved": True,

        "accumulation_device": "cpu",
    }

    return result.clamp_(0, 1), metadata


def clear_unused_cuda_memory(device):

    gc.collect()

    if device.type == "cuda":

        with torch.cuda.device(device):

            torch.cuda.empty_cache()


@torch.inference_mode()
def adaptive_restoration(
    model,
    images,
    device,
    max_direct_megapixels=DEFAULT_MAX_MEGAPIXELS,
    tile_size=DEFAULT_TILE_SIZE,
    overlap=DEFAULT_OVERLAP,
    force_tiled=False,
):

    validate_image_tensor(images)

    validate_tile_config(
        tile_size,
        overlap,
    )

    if images.shape[0] != 1:
        raise ValueError(
            "Adaptive restoration requires batch size 1."
        )

    if (
        not math.isfinite(max_direct_megapixels)
        or max_direct_megapixels <= 0
    ):
        raise ValueError(
            "Invalid direct inference limit."
        )

    if model.training:
        raise RuntimeError(
            "Restoration model must be in eval mode."
        )

    device = torch.device(device)

    images = images.detach().to(
        device="cpu",
        dtype=torch.float32,
    )

    height, width = images.shape[-2:]

    padded_height, padded_width = (
        padded_dimensions(height, width)
    )

    megapixels = padded_megapixels(
        height,
        width,
    )

    direct_oom = False

    if (
        not force_tiled
        and megapixels <= max_direct_megapixels
    ):

        try:

            restored = forward_restoration(
                model,
                images.to(device),
            )

            restored = restored.cpu()

            return restored, {
                "inference_mode": "direct",

                "tile_size": None,

                "tile_overlap": None,

                "tile_count": 1,

                "padded_height": padded_height,

                "padded_width": padded_width,

                "padded_megapixels": megapixels,

                "original_resolution_preserved": True,

                "fallback_reason": None,

                "direct_oom": False,
            }

        except torch.OutOfMemoryError:

            if device.type != "cuda":
                raise

            direct_oom = True

        # Release exception-held tensors before
        # starting the fallback operation.

        clear_unused_cuda_memory(device)

    if force_tiled:

        reason = "forced_tiled"

    elif direct_oom:

        reason = "cuda_out_of_memory"

    else:

        reason = "direct_size_limit"

    print(
        f"[TILED] {width}x{height} | "
        f"Reason: {reason} | "
        f"Tile: {tile_size} | "
        f"Overlap: {overlap}",
        flush=True,
    )

    restored, metadata = tiled_restoration(
        model=model,
        images=images,
        device=device,
        tile_size=tile_size,
        overlap=overlap,
    )

    metadata.update({
        "padded_megapixels": megapixels,

        "fallback_reason": reason,

        "direct_oom": direct_oom,
    })

    return restored, metadata
