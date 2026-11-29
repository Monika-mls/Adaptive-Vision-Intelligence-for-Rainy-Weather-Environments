
"""Tests for Medium Rain candidate generation."""

import numpy as np
import pytest

from vision.severity_phase2.generate_medium_pilot import (
    validate_triplet,
    generate_medium,
    degradation_metrics,
    validate_order,
    find_complete_triplets,
)


@pytest.fixture
def triplet():

    clean = np.full(
        (32, 32, 3),
        100,
        dtype=np.float32,
    )

    light = np.full(
        (32, 32, 3),
        110,
        dtype=np.float32,
    )

    heavy = np.full(
        (32, 32, 3),
        150,
        dtype=np.float32,
    )

    return light, heavy, clean


def test_valid_triplet(triplet):

    assert validate_triplet(*triplet)


def test_alpha_zero(triplet):

    light, heavy, clean = triplet

    medium = generate_medium(
        light, heavy, clean, 0
    )

    assert np.array_equal(
        medium,
        light,
    )


def test_alpha_one(triplet):

    light, heavy, clean = triplet

    medium = generate_medium(
        light, heavy, clean, 1
    )

    assert np.array_equal(
        medium,
        heavy,
    )


def test_alpha_half(triplet):

    medium = generate_medium(
        *triplet, 0.5
    )

    assert np.all(medium == 130)


@pytest.mark.parametrize(
    "alpha",
    [-0.1, 1.1, float("nan"), float("inf")],
)
def test_invalid_alpha(triplet, alpha):

    with pytest.raises(ValueError):

        generate_medium(
            *triplet,
            alpha,
        )


def test_output_dtype(triplet):

    medium = generate_medium(
        *triplet, 0.5
    )

    assert medium.dtype == np.uint8


def test_resolution_preserved(triplet):

    medium = generate_medium(
        *triplet, 0.5
    )

    assert medium.shape == triplet[0].shape


def test_invalid_dimensions(triplet):

    light, heavy, clean = triplet

    with pytest.raises(ValueError):

        generate_medium(
            light,
            heavy[:10],
            clean,
            0.5,
        )


def test_input_not_modified(triplet):

    before = [
        image.copy()
        for image in triplet
    ]

    generate_medium(
        *triplet,
        0.5,
    )

    for actual, expected in zip(
        triplet,
        before,
    ):

        assert np.array_equal(
            actual,
            expected,
        )


def test_negative_residual():

    clean = np.full(
        (32, 32, 3), 200,
        dtype=np.uint8,
    )

    light = np.full(
        (32, 32, 3), 100,
        dtype=np.uint8,
    )

    heavy = np.full(
        (32, 32, 3), 50,
        dtype=np.uint8,
    )

    medium = generate_medium(
        light,
        heavy,
        clean,
        0.5,
    )

    assert np.all(medium == 75)


def test_metrics(triplet):

    light, _, clean = triplet

    metrics = degradation_metrics(
        light,
        clean,
    )

    assert metrics["mae"] == 10

    assert metrics["rms"] == 10

    assert metrics["coverage"] == 100

    assert metrics["psnr"] > 0


def test_identical_image_metrics(triplet):

    _, _, clean = triplet

    metrics = degradation_metrics(
        clean,
        clean,
    )

    assert metrics["mae"] == 0

    assert metrics["rms"] == 0

    assert metrics["psnr"] is None

    assert metrics["ssim"] == pytest.approx(1)


def test_valid_metric_order(triplet):

    light, heavy, clean = triplet

    medium = generate_medium(
        light,
        heavy,
        clean,
        0.5,
    )

    checks = validate_order(

        degradation_metrics(light, clean),

        degradation_metrics(medium, clean),

        degradation_metrics(heavy, clean),
    )

    assert checks["status"] == (
        "numeric_screen_pass"
    )


def test_reversed_metric_order(triplet):

    light, heavy, clean = triplet

    medium = generate_medium(
        light,
        heavy,
        clean,
        0.5,
    )

    checks = validate_order(

        degradation_metrics(heavy, clean),

        degradation_metrics(medium, clean),

        degradation_metrics(light, clean),
    )

    assert checks["status"] == (
        "review_required"
    )


def make_record(
    image_id,
    severity,
    split="train",
    group="scene1",
):

    return {

        "scene_group_id": group,

        "image_id": image_id,

        "severity": severity,

        "split": split,
    }


def test_complete_triplet():

    rows = [

        make_record("1", "Light"),

        make_record("1", "Heavy"),

        make_record("1", "No Rain"),
    ]

    assert len(
        find_complete_triplets(rows)
    ) == 1


def test_incomplete_triplet():

    rows = [

        make_record("1", "Light"),

        make_record("1", "Heavy"),
    ]

    assert find_complete_triplets(rows) == []


def test_different_original_ids_not_mixed():

    rows = [

        make_record("1", "Light"),

        make_record("2", "Heavy"),

        make_record("3", "No Rain"),
    ]

    assert find_complete_triplets(rows) == []


def test_validation_excluded():

    rows = [

        make_record(
            "1", severity, "validation"
        )

        for severity in (
            "Light", "Heavy", "No Rain"
        )
    ]

    assert find_complete_triplets(rows) == []


def test_only_one_triplet_per_linked_group():

    rows = [

        make_record(image_id, severity)

        for image_id in ("1", "2")

        for severity in (
            "Light", "Heavy", "No Rain"
        )
    ]

    assert len(
        find_complete_triplets(rows)
    ) == 1
