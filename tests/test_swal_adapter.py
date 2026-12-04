
"""Unit tests for reusable SWAL restoration adapter."""

import pytest
import torch
import torch.nn as nn

from PIL import Image

import vision.deraining.swal_adapter as adapter


class DummySWAL(nn.Module):

    def forward(self, images):

        return images, [], []


@pytest.fixture
def restorer(monkeypatch):

    def fake_loader(*args, **kwargs):

        return DummySWAL().eval()

    monkeypatch.setattr(
        adapter,
        "load_swal_model",
        fake_loader,
    )

    instance = adapter.SWALRestorer(
        device="cpu"
    )

    yield instance

    instance.unload()


def test_lazy_loading(restorer):

    assert restorer.is_loaded is False


def test_explicit_loading(restorer):

    seconds = restorer.load()

    assert restorer.is_loaded

    assert seconds >= 0


def test_model_reuse(restorer):

    restorer.load()

    first_model = restorer.model

    seconds = restorer.load()

    assert restorer.model is first_model

    assert seconds == 0.0


def test_model_unloading(restorer):

    restorer.load()

    restorer.unload()

    assert restorer.model is None

    assert not restorer.is_loaded


def test_repeated_unloading(restorer):

    restorer.unload()

    restorer.unload()

    assert not restorer.is_loaded


def test_restore_rgb_image(restorer):

    image = Image.new(
        "RGB",
        (64, 64),
        "red",
    )

    result = restorer.restore(image)

    assert isinstance(
        result["image"],
        Image.Image,
    )

    assert result["image"].size == image.size

    assert result["metadata"]["model"] == "swal"


def test_odd_dimensions(restorer):

    image = Image.new(
        "RGB",
        (65, 63),
        "blue",
    )

    result = restorer.restore(image)

    assert result["image"].size == (65, 63)

    assert result["metadata"]["restored_size"] == [
        65, 63
    ]


def test_grayscale_conversion(restorer):

    image = Image.new(
        "L",
        (64, 64),
        128,
    )

    result = restorer.restore(image)

    assert result["image"].mode == "RGB"


def test_rgba_conversion(restorer):

    image = Image.new(
        "RGBA",
        (64, 64),
    )

    result = restorer.restore(image)

    assert result["image"].mode == "RGB"


def test_invalid_input(restorer):

    with pytest.raises(TypeError):

        restorer.restore("invalid")


def test_direct_metadata(restorer):

    image = Image.new("RGB", (64, 64))

    result = restorer.restore(image)

    metadata = result["metadata"]

    assert metadata["inference_mode"] == "direct"

    assert metadata["tile_count"] == 1

    assert metadata["resizing_performed"] is False

    assert metadata["training_performed"] is False


def test_forced_tiling(restorer):

    image = Image.new("RGB", (800, 800))

    result = restorer.restore(
        image,
        force_tiled=True,
    )

    metadata = result["metadata"]

    assert metadata["inference_mode"] == "tiled"

    assert metadata["tile_size"] == 768

    assert metadata["tile_overlap"] == 192

    assert metadata["tile_count"] == 4


def test_second_restore_reuses_model(restorer):

    image = Image.new("RGB", (64, 64))

    first = restorer.restore(image)

    second = restorer.restore(image)

    assert not first["metadata"][
        "model_already_loaded"
    ]

    assert second["metadata"][
        "model_already_loaded"
    ]

    assert second["metadata"][
        "model_load_seconds"
    ] == 0.0


def test_context_manager(restorer):

    with restorer as active:

        assert active.is_loaded

    assert not restorer.is_loaded


def test_context_manager_on_exception(restorer):

    with pytest.raises(RuntimeError):

        with restorer:

            raise RuntimeError(
                "Simulated failure"
            )

    assert not restorer.is_loaded


def test_cpu_memory_metadata(restorer):

    result = restorer.restore(
        Image.new("RGB", (32, 32))
    )

    metadata = result["metadata"]

    assert metadata["device"] == "cpu"

    assert metadata[
        "peak_gpu_allocated_mib"
    ] is None

    assert metadata[
        "peak_gpu_reserved_mib"
    ] is None


def test_reference_metrics_not_invented(restorer):

    result = restorer.restore(
        Image.new("RGB", (32, 32))
    )

    assert result["metadata"][
        "reference_metrics_computed"
    ] is False


def test_timing_metadata(restorer):

    result = restorer.restore(
        Image.new("RGB", (32, 32))
    )

    metadata = result["metadata"]

    assert metadata["inference_seconds"] >= 0

    assert metadata["model_load_seconds"] >= 0

    assert metadata["total_seconds"] >= (
        metadata["inference_seconds"]
    )


def test_smaller_tile_retry(monkeypatch):

    instance = adapter.SWALRestorer(
        device="cpu"
    )

    # Simulate CUDA policy without allocating
    # actual CUDA tensors.

    instance.device = torch.device("cuda")

    instance.model = DummySWAL().eval()

    monkeypatch.setattr(
        instance,
        "_clear_unused_memory",
        lambda: None,
    )

    attempts = []

    def fake_adaptive(**kwargs):

        attempts.append(
            kwargs["tile_size"]
        )

        if kwargs["tile_size"] == 768:

            raise torch.OutOfMemoryError(
                "Simulated OOM"
            )

        return kwargs["images"], {
            "inference_mode": "tiled",
            "tile_size": 512,
        }

    monkeypatch.setattr(
        adapter,
        "adaptive_restoration",
        fake_adaptive,
    )

    image = torch.rand(
        1, 3, 64, 64
    )

    restored, metadata = (
        instance._restore_tensor(image)
    )

    assert attempts == [768, 512]

    assert torch.equal(restored, image)

    assert metadata["smaller_tile_retry"]

    assert metadata["tile_size"] == 512


def test_cpu_oom_not_silently_retried(
    restorer,
    monkeypatch,
):

    restorer.load()

    def fake_adaptive(**kwargs):

        raise torch.OutOfMemoryError(
            "Simulated CPU OOM"
        )

    monkeypatch.setattr(
        adapter,
        "adaptive_restoration",
        fake_adaptive,
    )

    with pytest.raises(torch.OutOfMemoryError):

        restorer._restore_tensor(
            torch.rand(1, 3, 32, 32)
        )
