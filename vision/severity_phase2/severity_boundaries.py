
"""Continuous severity estimation and ordered decision boundaries."""

from itertools import combinations

import numpy as np
import torch

from vision.severity_phase2.metrics import calculate_metrics

from vision.severity_phase2.ordinal_metrics import (
    calculate_ordinal_metrics,
)


FIXED_THRESHOLDS = (0.5, 1.5, 2.5)

NUM_CLASSES = 4


def validate_thresholds(thresholds):

    thresholds = np.asarray(
        thresholds,
        dtype=np.float64,
    )

    if thresholds.shape != (3,):
        raise ValueError("Exactly three thresholds required.")

    if not np.isfinite(thresholds).all():
        raise ValueError("Non-finite thresholds.")

    if not (
        0 < thresholds[0]
        < thresholds[1]
        < thresholds[2]
        < 3
    ):
        raise ValueError(
            "Thresholds must be strictly increasing "
            "between zero and three."
        )

    return thresholds


def continuous_severity(probabilities):

    probabilities = np.asarray(
        probabilities,
        dtype=np.float64,
    )

    if (
        probabilities.ndim != 2
        or probabilities.shape[1] != NUM_CLASSES
        or len(probabilities) == 0
    ):
        raise ValueError(
            "Expected non-empty probabilities of shape [N, 4]."
        )

    if not np.isfinite(probabilities).all():
        raise ValueError("Non-finite probabilities.")

    if (
        (probabilities < 0).any()
        or (probabilities > 1).any()
    ):
        raise ValueError("Invalid probability values.")

    if not np.allclose(
        probabilities.sum(axis=1),
        1.0,
        atol=1e-6,
        rtol=1e-5,
    ):
        raise ValueError("Probabilities must sum to one.")

    indices = np.arange(
        NUM_CLASSES,
        dtype=np.float64,
    )

    scores = probabilities @ indices

    return np.clip(scores, 0.0, 3.0)


def validate_scores(scores):

    scores = np.asarray(
        scores,
        dtype=np.float64,
    )

    if scores.ndim != 1 or len(scores) == 0:
        raise ValueError("Expected non-empty severity scores.")

    if not np.isfinite(scores).all():
        raise ValueError("Non-finite severity scores.")

    if (scores < 0).any() or (scores > 3).any():
        raise ValueError("Severity scores outside [0, 3].")

    return scores


def validate_labels(labels):

    labels = np.asarray(labels)

    if labels.ndim != 1 or len(labels) == 0:
        raise ValueError("Expected non-empty class labels.")

    if not np.issubdtype(labels.dtype, np.integer):
        raise ValueError("Labels must be integers.")

    if (labels < 0).any() or (labels >= NUM_CLASSES).any():
        raise ValueError("Invalid severity label.")

    return labels.astype(np.int64)


def predict_from_scores(
    scores,
    thresholds=FIXED_THRESHOLDS,
):

    scores = validate_scores(scores)

    thresholds = validate_thresholds(thresholds)

    # A score equal to a threshold belongs to
    # the higher severity category.

    predictions = np.searchsorted(
        thresholds,
        scores,
        side="right",
    )

    return predictions.astype(np.int64)


def build_confusion_matrix(labels, predictions):

    labels = validate_labels(labels)

    predictions = validate_labels(predictions)

    if len(labels) != len(predictions):
        raise ValueError("Prediction count mismatch.")

    encoded = (
        labels * NUM_CLASSES
        + predictions
    )

    matrix = np.bincount(
        encoded,
        minlength=NUM_CLASSES ** 2,
    )

    return matrix.reshape(
        NUM_CLASSES,
        NUM_CLASSES,
    )


def evaluate_predictions(labels, predictions):

    matrix = build_confusion_matrix(
        labels,
        predictions,
    )

    matrix = torch.from_numpy(matrix)

    return {
        **calculate_metrics(matrix),
        **calculate_ordinal_metrics(matrix),
    }


def make_threshold_grid(step=0.05):

    if not np.isfinite(step) or not 0.01 <= step <= 0.5:
        raise ValueError(
            "Threshold step must be between 0.01 and 0.5."
        )

    grid = np.arange(
        step,
        3.0,
        step,
        dtype=np.float64,
    )

    grid = np.round(grid, 8)

    grid = grid[
        (grid > 0) & (grid < 3)
    ]

    if len(grid) < 3:
        raise ValueError("Threshold grid too small.")

    return grid


def fit_thresholds(
    scores,
    labels,
    step=0.05,
):

    scores = validate_scores(scores)

    labels = validate_labels(labels)

    if len(scores) != len(labels):
        raise ValueError("Score and label count mismatch.")

    if set(labels.tolist()) != set(range(NUM_CLASSES)):
        raise ValueError(
            "All four severity categories are required."
        )

    grid = make_threshold_grid(step)

    # Each candidate contains three ordered thresholds.

    candidates = np.asarray(
        list(combinations(range(len(grid)), 3)),
        dtype=np.int64,
    )

    # Build cumulative class counts below each threshold.
    # This avoids reclassifying every image for every
    # possible threshold combination.

    prefix = np.stack(
        [
            np.bincount(
                labels[scores < threshold],
                minlength=NUM_CLASSES,
            )
            for threshold in grid
        ],
        axis=0,
    )

    total = np.bincount(
        labels,
        minlength=NUM_CLASSES,
    )

    a, b, c = candidates.T

    # Shape: [number_of_candidates, actual_class, predicted_class]

    matrices = np.stack(
        [
            prefix[a],
            prefix[b] - prefix[a],
            prefix[c] - prefix[b],
            total - prefix[c],
        ],
        axis=2,
    )

    true_positive = np.diagonal(
        matrices,
        axis1=1,
        axis2=2,
    ).astype(np.float64)

    actual_counts = matrices.sum(axis=2)

    predicted_counts = matrices.sum(axis=1)

    denominator = (
        actual_counts + predicted_counts
    )

    class_f1 = np.divide(
        2 * true_positive,
        denominator,
        out=np.zeros_like(true_positive),
        where=denominator != 0,
    )

    macro_f1 = class_f1.mean(axis=1)

    indices = np.arange(NUM_CLASSES)

    distance = np.abs(
        indices[:, None]
        - indices[None, :]
    )

    severe_errors = matrices[
        :, distance >= 2
    ].sum(axis=1)

    absolute_errors = (
        matrices * distance
    ).sum(axis=(1, 2))

    # Primary objective: maximize Macro-F1.
    # First tie-break: minimize severe errors.
    # Second tie-break: minimize absolute severity error.

    order = np.lexsort(
        (
            absolute_errors,
            severe_errors,
            -np.round(macro_f1, 12),
        )
    )

    best = int(order[0])

    thresholds = grid[
        candidates[best]
    ].tolist()

    predictions = predict_from_scores(
        scores,
        thresholds,
    )

    metrics = evaluate_predictions(
        labels,
        predictions,
    )

    return {
        "thresholds": thresholds,
        "candidate_count": len(candidates),
        "grid_step": float(step),
        "fitting_metrics": metrics,
    }


def grouped_folds(
    scene_groups,
    n_splits=5,
    seed=42,
):

    scene_groups = np.asarray(
        scene_groups,
        dtype=str,
    )

    if scene_groups.ndim != 1:
        raise ValueError("Invalid scene group dimensions.")

    unique_groups = np.unique(scene_groups)

    if not 2 <= n_splits <= len(unique_groups):
        raise ValueError("Invalid number of folds.")

    rng = np.random.default_rng(seed)

    rng.shuffle(unique_groups)

    partitions = np.array_split(
        unique_groups,
        n_splits,
    )

    folds = []

    for held_out_groups in partitions:

        validation_mask = np.isin(
            scene_groups,
            held_out_groups,
        )

        fit_indices = np.flatnonzero(
            ~validation_mask
        )

        held_out_indices = np.flatnonzero(
            validation_mask
        )

        fit_groups = set(
            scene_groups[fit_indices]
        )

        held_out = set(
            scene_groups[held_out_indices]
        )

        if fit_groups & held_out:
            raise RuntimeError("Cross-fold scene leakage.")

        folds.append(
            (fit_indices, held_out_indices)
        )

    return folds
