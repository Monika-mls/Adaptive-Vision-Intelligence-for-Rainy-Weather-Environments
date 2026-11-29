
"""Tests for continuous severity and threshold optimization."""

import numpy as np
import pytest

from vision.severity_phase2.severity_boundaries import (
    validate_thresholds,
    continuous_severity,
    predict_from_scores,
    build_confusion_matrix,
    evaluate_predictions,
    make_threshold_grid,
    fit_thresholds,
    grouped_folds,
)


def test_exact_severity_scores():

    probabilities = np.eye(4)

    scores = continuous_severity(probabilities)

    np.testing.assert_allclose(
        scores,
        [0, 1, 2, 3],
    )


def test_weighted_severity_score():

    scores = continuous_severity([
        [0.1, 0.2, 0.3, 0.4]
    ])

    assert scores[0] == pytest.approx(2.0)


def test_uniform_probabilities():

    scores = continuous_severity([
        [0.25, 0.25, 0.25, 0.25]
    ])

    assert scores[0] == pytest.approx(1.5)


def test_invalid_probabilities():

    with pytest.raises(ValueError):

        continuous_severity([
            [1, 1, 1, 1]
        ])


def test_negative_probability():

    with pytest.raises(ValueError):

        continuous_severity([
            [-0.1, 0.1, 0.4, 0.6]
        ])


def test_nonfinite_probability():

    with pytest.raises(ValueError):

        continuous_severity([
            [np.nan, 0, 0, 1]
        ])


def test_valid_thresholds():

    result = validate_thresholds(
        [0.5, 1.5, 2.5]
    )

    np.testing.assert_allclose(
        result,
        [0.5, 1.5, 2.5],
    )


def test_unordered_thresholds():

    with pytest.raises(ValueError):

        validate_thresholds(
            [1.5, 0.5, 2.5]
        )


def test_duplicate_thresholds():

    with pytest.raises(ValueError):

        validate_thresholds(
            [0.5, 0.5, 2.5]
        )


def test_invalid_threshold_range():

    with pytest.raises(ValueError):

        validate_thresholds(
            [0, 1.5, 3]
        )


def test_fixed_boundary_predictions():

    scores = [
        0.1, 1.0, 2.0, 2.9
    ]

    predictions = predict_from_scores(scores)

    np.testing.assert_array_equal(
        predictions,
        [0, 1, 2, 3],
    )


def test_equal_threshold_uses_higher_class():

    predictions = predict_from_scores(
        [0.5, 1.5, 2.5]
    )

    np.testing.assert_array_equal(
        predictions,
        [1, 2, 3],
    )


def test_invalid_score():

    with pytest.raises(ValueError):

        predict_from_scores(
            [-0.1, 1.0]
        )


def test_confusion_matrix_orientation():

    matrix = build_confusion_matrix(
        [0, 3],
        [1, 2],
    )

    assert matrix[0, 1] == 1

    assert matrix[3, 2] == 1

    assert matrix.sum() == 2


def test_perfect_metrics():

    metrics = evaluate_predictions(
        [0, 1, 2, 3],
        [0, 1, 2, 3],
    )

    assert metrics["accuracy"] == 1

    assert metrics["macro_f1"] == 1

    assert metrics[
        "mean_absolute_severity_error"
    ] == 0


def test_threshold_grid():

    grid = make_threshold_grid(0.05)

    assert len(grid) == 59

    assert grid[0] == pytest.approx(0.05)

    assert grid[-1] == pytest.approx(2.95)


def test_threshold_fit_perfect_separation():

    scores = [
        0.1, 0.2,
        0.9, 1.0,
        1.7, 1.8,
        2.7, 2.8,
    ]

    labels = [
        0, 0,
        1, 1,
        2, 2,
        3, 3,
    ]

    fitted = fit_thresholds(
        scores,
        labels,
        step=0.1,
    )

    assert fitted[
        "fitting_metrics"
    ]["macro_f1"] == 1

    predictions = predict_from_scores(
        scores,
        fitted["thresholds"],
    )

    np.testing.assert_array_equal(
        predictions,
        labels,
    )


def test_threshold_fit_missing_class():

    with pytest.raises(ValueError):

        fit_thresholds(
            [0.1, 1.0, 2.0],
            [0, 1, 2],
        )


def test_threshold_fit_deterministic():

    scores = [
        0.1, 0.9, 1.8, 2.8
    ]

    labels = [
        0, 1, 2, 3
    ]

    first = fit_thresholds(
        scores,
        labels,
        step=0.1,
    )

    second = fit_thresholds(
        scores,
        labels,
        step=0.1,
    )

    assert first["thresholds"] == second["thresholds"]


def test_threshold_fit_matches_brute_force():

    from itertools import combinations

    scores = np.array([
        0.1, 0.9,
        0.8, 1.4,
        1.2, 2.0,
        1.9, 2.8,
    ])

    labels = np.repeat(
        np.arange(4),
        2,
    )

    fitted = fit_thresholds(
        scores,
        labels,
        step=0.5,
    )

    best_f1 = max(
        evaluate_predictions(
            labels,
            predict_from_scores(scores, thresholds),
        )["macro_f1"]

        for thresholds in combinations(
            make_threshold_grid(0.5),
            3,
        )
    )

    assert fitted[
        "fitting_metrics"
    ]["macro_f1"] == pytest.approx(best_f1)


def test_grouped_folds_no_scene_leakage():

    groups = np.repeat(
        [f"scene_{i}" for i in range(10)],
        4,
    )

    folds = grouped_folds(
        groups,
        n_splits=5,
    )

    for fit, held_out in folds:

        assert not (
            set(groups[fit])
            & set(groups[held_out])
        )


def test_grouped_folds_cover_all_images():

    groups = np.repeat(
        [f"scene_{i}" for i in range(10)],
        4,
    )

    folds = grouped_folds(
        groups,
        n_splits=5,
    )

    held_out = np.concatenate([
        indices
        for _, indices in folds
    ])

    np.testing.assert_array_equal(
        np.sort(held_out),
        np.arange(40),
    )


def test_grouped_folds_reproducible():

    groups = np.repeat(
        [f"scene_{i}" for i in range(10)],
        4,
    )

    first = grouped_folds(
        groups,
        seed=42,
    )

    second = grouped_folds(
        groups,
        seed=42,
    )

    for (a, b), (c, d) in zip(first, second):

        np.testing.assert_array_equal(a, c)

        np.testing.assert_array_equal(b, d)


def test_invalid_fold_count():

    with pytest.raises(ValueError):

        grouped_folds(
            ["scene_1", "scene_2"],
            n_splits=5,
        )
