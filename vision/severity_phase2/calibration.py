"""Probability calibration for four-class rain severity."""

import numpy as np
import torch
import torch.nn.functional as F

from vision.severity_phase2.severity_boundaries import (
    validate_labels,
)


EPSILON = 1e-12


def validate_probabilities(probabilities):

    probabilities = np.asarray(
        probabilities,
        dtype=np.float64,
    )

    if (
        probabilities.ndim != 2
        or probabilities.shape[1] != 4
        or len(probabilities) == 0
    ):
        raise ValueError("Expected probabilities [N, 4].")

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
    ):
        raise ValueError("Probabilities must sum to one.")

    return probabilities


def temperature_scale(probabilities, temperature=1.0):

    probabilities = validate_probabilities(
        probabilities
    )

    if not np.isfinite(temperature) or temperature <= 0:
        raise ValueError("Temperature must be positive.")

    if temperature == 1.0:
        return probabilities.copy()

    log_probabilities = np.log(
        np.clip(probabilities, EPSILON, 1.0)
    )

    scaled = log_probabilities / temperature

    scaled -= scaled.max(axis=1, keepdims=True)

    exponentials = np.exp(scaled)

    return (
        exponentials
        / exponentials.sum(axis=1, keepdims=True)
    )


def negative_log_likelihood(probabilities, labels):

    probabilities = validate_probabilities(
        probabilities
    )

    labels = validate_labels(labels)

    if len(probabilities) != len(labels):
        raise ValueError("Sample count mismatch.")

    selected = probabilities[
        np.arange(len(labels)),
        labels,
    ]

    return float(
        -np.log(
            np.clip(selected, EPSILON, 1.0)
        ).mean()
    )


def fit_temperature(probabilities, labels):

    probabilities = validate_probabilities(
        probabilities
    )

    labels = validate_labels(labels)

    if len(probabilities) != len(labels):
        raise ValueError("Sample count mismatch.")

    # A bounded, deterministic search.
    # Include 1.0 so that original confidence
    # remains an available candidate.

    candidates = np.unique(
        np.append(
            np.geomspace(0.1, 10.0, 401),
            1.0,
        )
    )

    best_temperature = 1.0

    best_loss = negative_log_likelihood(
        probabilities,
        labels,
    )

    for temperature in candidates:

        calibrated = temperature_scale(
            probabilities,
            float(temperature),
        )

        loss = negative_log_likelihood(
            calibrated,
            labels,
        )

        if loss < best_loss:

            best_loss = loss

            best_temperature = float(
                temperature
            )

    return {
        "temperature": best_temperature,

        "fitting_nll": best_loss,

        "original_nll": negative_log_likelihood(
            probabilities,
            labels,
        ),

        "candidate_count": len(candidates),
    }


def expected_calibration_error(
    probabilities,
    labels,
    n_bins=10,
):

    probabilities = validate_probabilities(
        probabilities
    )

    labels = validate_labels(labels)

    if len(probabilities) != len(labels):
        raise ValueError("Sample count mismatch.")

    if not isinstance(n_bins, int) or n_bins < 1:
        raise ValueError("Invalid number of bins.")

    predictions = probabilities.argmax(axis=1)

    confidence = probabilities.max(axis=1)

    correct = predictions == labels

    boundaries = np.linspace(
        0.0,
        1.0,
        n_bins + 1,
    )

    ece = 0.0

    bin_reports = []

    for index in range(n_bins):

        low = boundaries[index]

        high = boundaries[index + 1]

        if index == n_bins - 1:

            mask = (
                (confidence >= low)
                & (confidence <= high)
            )

        else:

            mask = (
                (confidence >= low)
                & (confidence < high)
            )

        count = int(mask.sum())

        if count:

            accuracy = float(correct[mask].mean())

            mean_confidence = float(
                confidence[mask].mean()
            )

            gap = abs(
                accuracy - mean_confidence
            )

            ece += (
                count / len(labels)
            ) * gap

        else:

            accuracy = None

            mean_confidence = None

            gap = None

        bin_reports.append({
            "lower": float(low),
            "upper": float(high),
            "count": count,
            "accuracy": accuracy,
            "mean_confidence": mean_confidence,
            "gap": gap,
        })

    return {
        "ece": float(ece),
        "bins": bin_reports,
    }


def calibration_metrics(probabilities, labels):

    probabilities = validate_probabilities(
        probabilities
    )

    labels = validate_labels(labels)

    if len(probabilities) != len(labels):
        raise ValueError("Sample count mismatch.")

    predictions = probabilities.argmax(axis=1)

    targets = np.eye(4)[labels]

    brier = np.square(
        probabilities - targets
    ).sum(axis=1).mean()

    calibration = expected_calibration_error(
        probabilities,
        labels,
    )

    return {
        "accuracy": float(
            (predictions == labels).mean()
        ),

        "mean_confidence": float(
            probabilities.max(axis=1).mean()
        ),

        "negative_log_likelihood":
            negative_log_likelihood(
                probabilities,
                labels,
            ),

        "brier_score": float(brier),

        "expected_calibration_error":
            calibration["ece"],

        "reliability_bins":
            calibration["bins"],
    }