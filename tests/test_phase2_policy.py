
import math

import pytest

from vision.deraining.phase2_policy import (
    calibrate_probabilities,
    select_restoration_policy,
)


@pytest.mark.parametrize(
    "probabilities, expected",
    [
        ((0.97, 0.01, 0.01, 0.01), "bypass"),
        ((0.01, 0.97, 0.01, 0.01), "prenet"),
        ((0.01, 0.01, 0.97, 0.01), "swal"),
        ((0.01, 0.01, 0.01, 0.97), "swal"),
    ],
)
def test_balanced_routing(probabilities, expected):

    result = select_restoration_policy(
        probabilities,
        policy="balanced",
    )

    assert result["selected_model"] == expected


@pytest.mark.parametrize(
    "probabilities",
    [
        (0.01, 0.97, 0.01, 0.01),
        (0.01, 0.01, 0.97, 0.01),
        (0.01, 0.01, 0.01, 0.97),
    ],
)
def test_performance_routing(probabilities):

    result = select_restoration_policy(
        probabilities,
        policy="performance",
    )

    assert result["selected_model"] == "swal"


def test_performance_clean_bypass():

    result = select_restoration_policy(
        (0.97, 0.01, 0.01, 0.01),
        policy="performance",
    )

    assert result["selected_model"] == "bypass"


def test_original_heavy_mapping():

    result = select_restoration_policy(
        (0.01, 0.01, 0.01, 0.97),
        policy="original",
    )

    assert result["selected_model"] == "restormer"


def test_assisted_clean_accepted():

    result = select_restoration_policy(
        (0.997, 0.001, 0.001, 0.001),
        policy="assisted",
    )

    assert result["status"] == "accepted"

    assert result["selected_model"] == "bypass"


@pytest.mark.parametrize(
    "probabilities",
    [
        (0.001, 0.997, 0.001, 0.001),
        (0.001, 0.001, 0.997, 0.001),
        (0.001, 0.001, 0.001, 0.997),
    ],
)
def test_assisted_rain_blocked(probabilities):

    result = select_restoration_policy(
        probabilities,
        policy="assisted",
    )

    assert result["status"] == "manual_required"

    assert result["selected_model"] is None


def test_assisted_uncertain_clean():

    result = select_restoration_policy(
        (0.4, 0.3, 0.2, 0.1),
        policy="assisted",
    )

    assert result["selected_model"] is None


def test_uncertain_automatic_warning():

    result = select_restoration_policy(
        (0.1, 0.4, 0.3, 0.2),
        policy="balanced",
    )

    assert result["low_confidence_warning"]

    assert result["selected_model"] == "prenet"


@pytest.mark.parametrize(
    "model",
    ["bypass", "prenet", "swal", "restormer"],
)
def test_manual_selection(model):

    result = select_restoration_policy(
        (0.25, 0.25, 0.25, 0.25),
        policy="manual",
        manual_model=model,
    )

    assert result["selected_model"] == model

    assert result["status"] == "manual_selected"


def test_invalid_manual_model():

    with pytest.raises(ValueError):

        select_restoration_policy(
            (0.25, 0.25, 0.25, 0.25),
            policy="manual",
            manual_model="invalid",
        )


def test_invalid_policy():

    with pytest.raises(ValueError):

        select_restoration_policy(
            (0.25, 0.25, 0.25, 0.25),
            policy="unknown",
        )


@pytest.mark.parametrize(
    "probabilities",
    [
        (0.5, 0.5),
        (0.1, 0.1, 0.1, 0.1),
        (-0.1, 0.4, 0.4, 0.3),
        (math.nan, 0.3, 0.3, 0.4),
        (math.inf, 0.0, 0.0, 0.0),
    ],
)
def test_invalid_probabilities(probabilities):

    with pytest.raises(ValueError):

        select_restoration_policy(probabilities)


def test_calibration_preserves_argmax():

    raw = (0.1, 0.2, 0.3, 0.4)

    calibrated = calibrate_probabilities(raw)

    assert max(range(4), key=raw.__getitem__) == (
        max(
            range(4),
            key=calibrated.__getitem__,
        )
    )


def test_calibration_reduces_peak_confidence():

    raw = (0.97, 0.01, 0.01, 0.01)

    calibrated = calibrate_probabilities(raw)

    assert max(calibrated) < max(raw)


def test_calibration_probability_sum():

    calibrated = calibrate_probabilities(
        (0.1, 0.2, 0.3, 0.4)
    )

    assert sum(calibrated) == pytest.approx(1.0)


def test_temperature_one():

    raw = (0.1, 0.2, 0.3, 0.4)

    assert calibrate_probabilities(
        raw,
        temperature=1.0,
    ) == pytest.approx(raw)


def test_invalid_temperature():

    with pytest.raises(ValueError):

        calibrate_probabilities(
            (0.25, 0.25, 0.25, 0.25),
            temperature=0,
        )


def test_deterministic_tie():

    result = select_restoration_policy(
        (0.25, 0.25, 0.25, 0.25),
        policy="balanced",
    )

    assert result["predicted_severity"] == "No Rain"

    assert result["confidence_margin"] == 0

    assert result["low_confidence_warning"]


def test_zero_probability_support():

    calibrated = calibrate_probabilities(
        (1.0, 0.0, 0.0, 0.0)
    )

    assert calibrated == (1.0, 0.0, 0.0, 0.0)
