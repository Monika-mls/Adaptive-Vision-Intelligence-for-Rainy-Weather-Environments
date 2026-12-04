
"""Tests for adaptive and tiled SWAL restoration."""

import pytest
import torch
import torch.nn as nn

from vision.deraining.swal_tiled import (
    validate_tile_config,
    padded_dimensions,
    padded_megapixels,
    tile_starts,
    blending_window,
    tiled_restoration,
    adaptive_restoration,
)


class DummySWAL(nn.Module):

    def forward(self, images):

        return images, [], []


class ConstantSWAL(nn.Module):

    def forward(self, images):

        return torch.full_like(
            images, 0.5
        ), [], []


def test_valid_tile_config():

    validate_tile_config(512, 128)


def test_invalid_tile_alignment():

    with pytest.raises(ValueError):

        validate_tile_config(500, 128)


def test_invalid_overlap_alignment():

    with pytest.raises(ValueError):

        validate_tile_config(512, 100)


def test_overlap_equal_to_tile():

    with pytest.raises(ValueError):

        validate_tile_config(512, 512)


def test_negative_overlap():

    with pytest.raises(ValueError):

        validate_tile_config(512, -32)


def test_padded_dimensions():

    assert padded_dimensions(
        1080, 1920
    ) == (1088, 1920)


def test_padded_odd_dimensions():

    assert padded_dimensions(
        63, 65
    ) == (64, 96)


def test_padded_megapixels():

    assert padded_megapixels(
        1080, 1920
    ) == pytest.approx(2.08896)


def test_single_tile():

    assert tile_starts(
        256, 512, 128
    ) == [0]


def test_exact_tile_size():

    assert tile_starts(
        512, 512, 128
    ) == [0]


def test_final_tile_alignment():

    assert tile_starts(
        1024, 512, 128
    ) == [0, 384, 512]


def test_tile_positions_aligned():

    positions = tile_starts(
        2048, 512, 128
    )

    assert all(
        position % 32 == 0
        for position in positions
    )


def test_complete_tile_coverage():

    length = 1088

    starts = tile_starts(
        length, 512, 128
    )

    coverage = torch.zeros(length)

    for start in starts:

        coverage[start:start + 512] += 1

    assert (coverage > 0).all()


def test_window_shape():

    window = blending_window(64, 96)

    assert window.shape == (
        1, 1, 64, 96
    )


def test_window_positive():

    window = blending_window(64, 96)

    assert (window > 0).all()

    assert torch.isfinite(window).all()


def test_window_centre_weight():

    window = blending_window(64, 64)

    assert (
        window[0, 0, 32, 32]
        > window[0, 0, 0, 0]
    )


def test_tiled_identity_reconstruction():

    model = DummySWAL().eval()

    image = torch.rand(
        1, 3, 157, 191
    )

    restored, metadata = tiled_restoration(
        model,
        image,
        device="cpu",
        tile_size=64,
        overlap=32,
    )

    assert restored.shape == image.shape

    assert torch.allclose(
        restored,
        image,
        atol=1e-6,
    )

    assert metadata["tile_count"] > 1


def test_tiled_constant_reconstruction():

    model = ConstantSWAL().eval()

    image = torch.rand(
        1, 3, 157, 191
    )

    restored, metadata = tiled_restoration(
        model,
        image,
        device="cpu",
        tile_size=64,
        overlap=32,
    )

    assert torch.allclose(
        restored,
        torch.full_like(image, 0.5),
        atol=1e-6,
    )


def test_small_image_tiled():

    model = DummySWAL().eval()

    image = torch.rand(
        1, 3, 17, 29
    )

    restored, metadata = tiled_restoration(
        model,
        image,
        device="cpu",
        tile_size=64,
        overlap=32,
    )

    assert restored.shape == image.shape

    assert metadata["tile_count"] == 1


def test_adaptive_direct():

    model = DummySWAL().eval()

    image = torch.rand(
        1, 3, 64, 64
    )

    restored, metadata = adaptive_restoration(
        model,
        image,
        device="cpu",
    )

    assert metadata["inference_mode"] == "direct"

    assert metadata["fallback_reason"] is None

    assert torch.equal(restored, image)


def test_adaptive_size_fallback():

    model = DummySWAL().eval()

    image = torch.rand(
        1, 3, 128, 128
    )

    restored, metadata = adaptive_restoration(
        model,
        image,
        device="cpu",
        max_direct_megapixels=0.001,
        tile_size=64,
        overlap=32,
    )

    assert metadata["inference_mode"] == "tiled"

    assert (
        metadata["fallback_reason"]
        == "direct_size_limit"
    )

    assert torch.allclose(
        restored,
        image,
        atol=1e-6,
    )


def test_force_tiled():

    model = DummySWAL().eval()

    image = torch.rand(
        1, 3, 128, 128
    )

    restored, metadata = adaptive_restoration(
        model,
        image,
        device="cpu",
        tile_size=64,
        overlap=32,
        force_tiled=True,
    )

    assert metadata["inference_mode"] == "tiled"

    assert metadata["fallback_reason"] == "forced_tiled"

    assert restored.shape == image.shape


def test_invalid_direct_limit():

    with pytest.raises(ValueError):

        adaptive_restoration(
            DummySWAL().eval(),
            torch.rand(1, 3, 64, 64),
            device="cpu",
            max_direct_megapixels=0,
        )


def test_invalid_batch_size():

    with pytest.raises(ValueError):

        tiled_restoration(
            DummySWAL().eval(),
            torch.rand(2, 3, 64, 64),
            device="cpu",
        )


def test_training_mode_rejected():

    with pytest.raises(RuntimeError):

        adaptive_restoration(
            DummySWAL().train(),
            torch.rand(1, 3, 64, 64),
            device="cpu",
        )


@pytest.mark.skipif(
    not torch.cuda.is_available(),
    reason="CUDA unavailable",
)
def test_cuda_tiled_reconstruction():

    model = DummySWAL().cuda().eval()

    image = torch.rand(
        1, 3, 157, 191
    )

    restored, metadata = tiled_restoration(
        model,
        image,
        device="cuda",
        tile_size=64,
        overlap=32,
    )

    assert restored.device.type == "cpu"

    assert restored.shape == image.shape

    assert torch.allclose(
        restored,
        image,
        atol=1e-6,
    )


@pytest.mark.skipif(
    not torch.cuda.is_available(),
    reason="CUDA unavailable",
)
def test_cuda_oom_fallback():

    class SimulatedOOM(nn.Module):

        def forward(self, images):

            if max(images.shape[-2:]) > 64:

                raise torch.OutOfMemoryError(
                    "Simulated CUDA OOM"
                )

            return images, [], []

    model = SimulatedOOM().cuda().eval()

    image = torch.rand(
        1, 3, 128, 128
    )

    restored, metadata = adaptive_restoration(
        model,
        image,
        device="cuda",
        tile_size=64,
        overlap=32,
    )

    assert metadata["inference_mode"] == "tiled"

    assert metadata["direct_oom"] is True

    assert (
        metadata["fallback_reason"]
        == "cuda_out_of_memory"
    )

    assert torch.allclose(
        restored,
        image,
        atol=1e-6,
    )
