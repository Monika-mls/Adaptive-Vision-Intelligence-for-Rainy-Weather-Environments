import numpy as np
import pytest

from vision.severity_phase2.calibration import (
    temperature_scale,
    fit_temperature,
    negative_log_likelihood,
    expected_calibration_error,
    calibration_metrics,
)

from vision.severity_phase2.routing_policy import (
    acceptance_mask,
    route_prediction,
    evaluate_policy,
    fit_class_thresholds,
)


@pytest.fixture
def probabilities():

    return np.array([
        [0.90, 0.04, 0.03, 0.03],
        [0.05, 0.80, 0.10, 0.05],
        [0.02, 0.10, 0.80, 0.08],
        [0.01, 0.04, 0.05, 0.90],
    ])


def test_identity_temperature(probabilities):

    np.testing.assert_allclose(
        temperature_scale(probabilities, 1.0),
        probabilities,
    )


def test_probability_normalization(probabilities):

    result = temperature_scale(
        probabilities,
        2.0,
    )

    np.testing.assert_allclose(
        result.sum(axis=1),
        np.ones(4),
    )


def test_argmax_preserved(probabilities):

    for temperature in (0.5, 1, 2, 5):

        result = temperature_scale(
            probabilities,
            temperature,
        )

        np.testing.assert_array_equal(
            result.argmax(axis=1),
            probabilities.argmax(axis=1),
        )


def test_higher_temperature_softens(probabilities):

    result = temperature_scale(
        probabilities,
        2.0,
    )

    assert (
        result.max(axis=1)
        < probabilities.max(axis=1)
    ).all()


def test_invalid_temperature(probabilities):

    with pytest.raises(ValueError):

        temperature_scale(
            probabilities,
            0,
        )


def test_invalid_probability_sum():

    with pytest.raises(ValueError):

        temperature_scale(
            [[1, 1, 1, 1]],
            1.0,
        )


def test_temperature_fit_improves_nll(probabilities):

    labels = np.array([0, 1, 2, 3])

    fitted = fit_temperature(
        probabilities,
        labels,
    )

    assert (
        fitted["fitting_nll"]
        <= fitted["original_nll"]
    )


def test_perfect_nll():

    probabilities = np.eye(4)

    labels = np.arange(4)

    assert negative_log_likelihood(
        probabilities,
        labels,
    ) == pytest.approx(0)


def test_perfect_calibration():

    result = expected_calibration_error(
        np.eye(4),
        np.arange(4),
    )

    assert result["ece"] == 0


def test_perfect_brier_score():

    result = calibration_metrics(
        np.eye(4),
        np.arange(4),
    )

    assert result["brier_score"] == 0

    assert result["accuracy"] == 1


def test_all_predictions_accepted(probabilities):

    result = acceptance_mask(
        probabilities,
        [0.5] * 4,
    )

    assert result.all()


def test_all_predictions_blocked(probabilities):

    result = acceptance_mask(
        probabilities,
        [1.01] * 4,
    )

    assert not result.any()


def test_margin_blocks_prediction():

    result = route_prediction(
        [0.01, 0.32, 0.33, 0.34],
        [0.30] * 4,
        minimum_margin=0.05,
    )

    assert not result["accepted"]

    assert result["route"] is None


def test_heavy_route():

    result = route_prediction(
        [0.01, 0.02, 0.07, 0.90],
        [0.75] * 4,
    )

    assert result["accepted"]

    assert result["route"] == "restormer"


def test_medium_route():

    result = route_prediction(
        [0.01, 0.02, 0.90, 0.07],
        [0.75] * 4,
    )

    assert result["route"] == "swal"


def test_clean_bypass():

    result = route_prediction(
        [0.98, 0.01, 0.005, 0.005],
        [0.95, 0.75, 0.75, 0.75],
    )

    assert result["route"] == "bypass"


def test_uncertain_bypass_blocked():

    result = route_prediction(
        [0.60, 0.30, 0.05, 0.05],
        [0.95, 0.75, 0.75, 0.75],
    )

    assert result["status"] == "blocked_uncertain"

    assert result["manual_selection_required"]


def test_incorrect_bypass_count(probabilities):

    labels = np.array([1, 1, 2, 3])

    metrics = evaluate_policy(
        probabilities,
        labels,
        [0] * 4,
    )

    assert metrics["unsafe_bypass_count"] == 1

    assert metrics["accepted_accuracy"] == 0.75


def test_zero_coverage(probabilities):

    metrics = evaluate_policy(
        probabilities,
        np.arange(4),
        [1.01] * 4,
    )

    assert metrics["coverage"] == 0

    assert metrics["accepted_accuracy"] is None


def test_fit_policy_perfect(probabilities):

    result = fit_class_thresholds(
        probabilities,
        np.arange(4),
        minimum_samples=1,
    )

    assert (
        result["fitting_metrics"]["coverage"]
        == 1.0
    )


def test_fit_policy_insufficient_support(probabilities):

    result = fit_class_thresholds(
        probabilities,
        np.arange(4),
        minimum_samples=10,
    )

    assert result["thresholds"] == [1.01] * 4


def test_invalid_margin(probabilities):

    with pytest.raises(ValueError):

        acceptance_mask(
            probabilities,
            [0.5] * 4,
            minimum_margin=-0.1,
        )