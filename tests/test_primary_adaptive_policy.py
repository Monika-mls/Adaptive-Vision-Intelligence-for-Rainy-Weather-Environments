
"""Regression tests for the primary severity-adaptive architecture."""

import inspect

import pytest

from vision.deraining.phase2_policy import (
    select_restoration_policy,
)

from vision.severity_phase2.inference import (
    SeverityPredictor,
)

from vision.pipeline.adaptive_vision import (
    run_pipeline,
)


@pytest.mark.parametrize(
    "probabilities, expected_severity, expected_model",
    [
        (
            [0.99, 0.004, 0.003, 0.003],
            "No Rain",
            "bypass",
        ),
        (
            [0.01, 0.95, 0.02, 0.02],
            "Light",
            "prenet",
        ),
        (
            [0.01, 0.02, 0.95, 0.02],
            "Medium",
            "swal",
        ),
        (
            [0.01, 0.02, 0.02, 0.95],
            "Heavy",
            "restormer",
        ),
    ],
)
def test_primary_default_routing(
    probabilities,
    expected_severity,
    expected_model,
):

    decision = select_restoration_policy(
        probabilities
    )

    assert decision["policy"] == "original"

    assert (
        decision["predicted_severity"]
        == expected_severity
    )

    assert (
        decision["selected_model"]
        == expected_model
    )


def test_predictor_default_policy():

    parameters = inspect.signature(
        SeverityPredictor.predict
    ).parameters

    assert (
        parameters["policy"].default
        == "original"
    )


def test_pipeline_default_policy():

    parameters = inspect.signature(
        run_pipeline
    ).parameters

    assert (
        parameters["policy"].default
        == "original"
    )


def test_balanced_baseline_preserved():

    result = select_restoration_policy(
        [0.01, 0.02, 0.02, 0.95],
        policy="balanced",
    )

    assert result["selected_model"] == "swal"


def test_performance_baseline_preserved():

    result = select_restoration_policy(
        [0.01, 0.95, 0.02, 0.02],
        policy="performance",
    )

    assert result["selected_model"] == "swal"


def test_assisted_rainy_image_is_blocked():

    result = select_restoration_policy(
        [0.01, 0.02, 0.02, 0.95],
        policy="assisted",
    )

    assert result["status"] == "manual_required"

    assert result["selected_model"] is None


def test_assisted_clean_image_bypass():

    result = select_restoration_policy(
        [0.99, 0.004, 0.003, 0.003],
        policy="assisted",
    )

    assert result["status"] == "accepted"

    assert result["selected_model"] == "bypass"
