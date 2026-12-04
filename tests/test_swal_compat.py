
"""Unit tests for SWAL compatibility helpers."""

import pytest
import torch
import torch.nn as nn

from vision.deraining.swal_compat import (
    extract_generator_state,
    validate_image_tensor,
    pad_to_alignment,
    extract_restoration,
    forward_restoration,
    parameter_summary,
)


def test_direct_state_dictionary():

    state = {
        "weight": torch.ones(2, 2),

        "bias": torch.zeros(2),
    }

    result = extract_generator_state(
        state
    )

    assert set(result) == set(state)

    assert torch.equal(
        result["weight"],
        state["weight"],
    )


def test_nested_generator_checkpoint():

    state = {
        "epoch": 10,

        "G": {
            "weight": torch.ones(2, 2),
        },

        "D": {
            "weight": torch.zeros(2, 2),
        },
    }

    result = extract_generator_state(
        state
    )

    assert list(result) == ["weight"]

    assert torch.equal(
        result["weight"],
        state["G"]["weight"],
    )


def test_nested_state_dictionary():

    state = {
        "state_dict": {
            "weight": torch.ones(2, 2),
        },
    }

    result = extract_generator_state(
        state
    )

    assert "weight" in result


def test_dataparallel_prefix_removed():

    state = {
        "module.weight": torch.ones(2, 2),

        "module.bias": torch.zeros(2),
    }

    result = extract_generator_state(
        state
    )

    assert set(result) == {
        "weight",
        "bias",
    }


def test_generator_prefix_removed():

    state = {
        "module.G.weight":
            torch.ones(2, 2),
    }

    result = extract_generator_state(
        state
    )

    assert "weight" in result


def test_empty_checkpoint_rejected():

    with pytest.raises(ValueError):

        extract_generator_state({})


def test_invalid_checkpoint_type():

    with pytest.raises(TypeError):

        extract_generator_state(
            "invalid"
        )


def test_non_tensor_state_rejected():

    with pytest.raises(ValueError):

        extract_generator_state({
            "weight": "invalid"
        })


def test_nonfinite_weights_rejected():

    with pytest.raises(RuntimeError):

        extract_generator_state({
            "weight": torch.tensor(
                [float("nan")]
            )
        })


def test_valid_input_tensor():

    validate_image_tensor(
        torch.rand(1, 3, 64, 64)
    )


def test_non_rgb_input_rejected():

    with pytest.raises(ValueError):

        validate_image_tensor(
            torch.rand(1, 1, 64, 64)
        )


def test_invalid_tensor_range():

    with pytest.raises(ValueError):

        validate_image_tensor(
            torch.full(
                (1, 3, 64, 64),
                2.0,
            )
        )


def test_nonfinite_input_rejected():

    with pytest.raises(ValueError):

        validate_image_tensor(
            torch.full(
                (1, 3, 64, 64),
                float("nan"),
            )
        )


def test_integer_input_rejected():

    with pytest.raises(ValueError):

        validate_image_tensor(
            torch.zeros(
                1, 3, 64, 64,

                dtype=torch.uint8,
            )
        )


def test_aligned_image_unchanged():

    image = torch.rand(
        1, 3, 64, 96
    )

    padded, size = pad_to_alignment(
        image
    )

    assert size == (64, 96)

    assert torch.equal(
        padded,
        image,
    )


def test_odd_image_alignment():

    image = torch.rand(
        1, 3, 63, 65
    )

    padded, size = pad_to_alignment(
        image
    )

    assert padded.shape == (
        1, 3, 64, 96
    )

    assert size == (63, 65)

    assert torch.equal(
        padded[:, :, :63, :65],
        image,
    )


def test_small_image_alignment():

    padded, size = pad_to_alignment(
        torch.rand(1, 3, 1, 2)
    )

    assert padded.shape == (
        1, 3, 32, 32
    )

    assert size == (1, 2)


def test_batch_alignment():

    padded, size = pad_to_alignment(
        torch.rand(4, 3, 35, 70)
    )

    assert padded.shape == (
        4, 3, 64, 96
    )

    assert size == (35, 70)


def test_invalid_alignment():

    with pytest.raises(ValueError):

        pad_to_alignment(
            torch.rand(1, 3, 32, 32),

            alignment=0,
        )


def test_extract_first_output():

    image = torch.rand(
        1, 3, 32, 32
    )

    restored = extract_restoration(
        (image, [], []),

        image.shape,
    )

    assert torch.equal(
        restored,
        image,
    )


def test_wrong_output_count():

    image = torch.rand(
        1, 3, 32, 32
    )

    with pytest.raises(ValueError):

        extract_restoration(
            (image, []),

            image.shape,
        )


def test_wrong_output_shape():

    with pytest.raises(RuntimeError):

        extract_restoration(
            (
                torch.rand(1, 3, 16, 16),

                [],

                [],
            ),

            (1, 3, 32, 32),
        )


def test_invalid_output_range():

    with pytest.raises(RuntimeError):

        extract_restoration(
            (
                torch.full(
                    (1, 3, 32, 32),
                    2.0,
                ),

                [],

                [],
            ),

            (1, 3, 32, 32),
        )


def test_nonfinite_output_rejected():

    with pytest.raises(RuntimeError):

        extract_restoration(
            (
                torch.full(
                    (1, 3, 32, 32),
                    float("nan"),
                ),

                [],

                [],
            ),

            (1, 3, 32, 32),
        )


class DummySWAL(nn.Module):

    def forward(self, images):

        return images, [], []


def test_original_dimensions_restored():

    model = DummySWAL().eval()

    images = torch.rand(
        1, 3, 63, 65
    )

    restored = forward_restoration(
        model,
        images,
    )

    assert restored.shape == images.shape

    assert torch.equal(
        restored,
        images,
    )


def test_training_mode_rejected():

    model = DummySWAL().train()

    with pytest.raises(RuntimeError):

        forward_restoration(
            model,

            torch.rand(1, 3, 32, 32),
        )


def test_parameter_summary():

    model = nn.Linear(
        10,
        4,
    )

    result = parameter_summary(model)

    assert result["total_parameters"] == 44

    assert result["trainable_parameters"] == 44


@pytest.mark.skipif(
    not torch.cuda.is_available(),

    reason="CUDA unavailable",
)
def test_cuda_padding_and_cropping():

    model = DummySWAL().cuda().eval()

    images = torch.rand(
        1, 3, 63, 65,

        device="cuda",
    )

    restored = forward_restoration(
        model,
        images,
    )

    assert restored.is_cuda

    assert restored.shape == images.shape

    assert torch.equal(
        restored,
        images,
    )


from vision.deraining.swal_compat import (
    NETWORK_SOURCE,
    WAVELET_FILE,
    load_upstream_module,
)


requires_upstream = pytest.mark.skipif(
    not NETWORK_SOURCE.is_file()
    or not WAVELET_FILE.is_file(),
    reason="SWAL upstream files unavailable",
)


@requires_upstream
def test_upstream_wavelet_constructor():

    module = load_upstream_module()

    transform = module.WaveletTransform(
        scale=1,
        dec=True,
        cdim=3,
    ).float()

    assert isinstance(
        transform,
        nn.Module,
    )

    image = torch.rand(
        1, 3, 32, 32
    )

    with torch.inference_mode():

        result = transform(image)

    assert result.shape == (
        1, 12, 16, 16
    )

    assert torch.isfinite(result).all()


@requires_upstream
def test_upstream_inverse_wavelet_constructor():

    module = load_upstream_module()

    transform = module.WaveletTransform(
        scale=1,
        dec=False,
        cdim=3,
    ).float()

    coefficients = torch.rand(
        1, 12, 16, 16
    )

    with torch.inference_mode():

        result = transform(coefficients)

    assert result.shape == (
        1, 3, 32, 32
    )

    assert torch.isfinite(result).all()


@requires_upstream
def test_upstream_generator_constructor():

    module = load_upstream_module()

    model = module.Generator(
        ngf=16
    )

    assert isinstance(
        model,
        nn.Module,
    )

    assert len(model.down) == 5

    assert len(model.up) == 5


@requires_upstream
def test_upstream_generator_forward():

    module = load_upstream_module()

    model = module.Generator(
        ngf=16
    ).float().eval()

    image = torch.rand(
        1, 3, 32, 32
    )

    with torch.inference_mode():

        restored = forward_restoration(
            model,
            image,
        )

    assert restored.shape == image.shape

    assert torch.isfinite(restored).all()

    assert restored.min() >= 0

    assert restored.max() <= 1
