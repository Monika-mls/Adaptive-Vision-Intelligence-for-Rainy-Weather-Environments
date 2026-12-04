import pytest
import torch

from PIL import Image

from phase2_checks.compare_severity_preprocessing import (
    extract_patches,
    build_patch_batch,
    PATCH_SIZE,
)


def test_five_patches():

    image = Image.new(
        "RGB",
        (1024, 768),
    )

    patches = extract_patches(image)

    assert len(patches) == 5


def test_patch_dimensions():

    image = Image.new(
        "RGB",
        (1024, 768),
    )

    patches = extract_patches(image)

    assert all(
        patch.size == (224, 224)
        for patch in patches
    )


def test_small_image():

    image = Image.new(
        "RGB",
        (100, 100),
    )

    patches = extract_patches(image)

    assert len(patches) == 1

    assert patches[0].size == (224, 224)


def test_exact_patch_size():

    image = Image.new(
        "RGB",
        (224, 224),
    )

    patches = extract_patches(image)

    assert len(patches) == 1


def test_invalid_patch_size():

    image = Image.new(
        "RGB",
        (500, 500),
    )

    with pytest.raises(ValueError):

        extract_patches(image, 0)


def test_patch_batch(tmp_path):

    path = tmp_path / "sample.png"

    Image.new(
        "RGB",
        (1024, 768),
    ).save(path)

    batch = build_patch_batch(path)

    assert batch.shape == (
        5, 3, PATCH_SIZE, PATCH_SIZE
    )

    assert batch.dtype == torch.float32

    assert torch.isfinite(batch).all()


def test_original_image_unchanged():

    image = Image.new(
        "RGB",
        (1024, 768),
    )

    original = image.tobytes()

    extract_patches(image)

    assert image.tobytes() == original


def test_grayscale_conversion():

    image = Image.new(
        "L",
        (500, 500),
    )

    patches = extract_patches(image)

    assert all(
        patch.mode == "RGB"
        for patch in patches
    )