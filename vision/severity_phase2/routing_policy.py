"""Confidence-aware restoration routing."""

import numpy as np

from vision.severity_phase2.calibration import (
    validate_probabilities,
)

from vision.severity_phase2.severity_boundaries import (
    validate_labels,
)


CLASS_NAMES = (
    "No Rain",
    "Light",
    "Medium",
    "Heavy",
)

MODEL_ROUTES = {
    "No Rain": "bypass",
    "Light": "prenet",
    "Medium": "swal",
    "Heavy": "restormer",
}


def validate_policy(thresholds, minimum_margin):

    thresholds = np.asarray(
        thresholds,
        dtype=np.float64,
    )

    if thresholds.shape != (4,):
        raise ValueError("Four thresholds required.")

    if not np.isfinite(thresholds).all():
        raise ValueError("Invalid thresholds.")

    if (
        (thresholds < 0).any()
        or (thresholds > 1.01).any()
    ):
        raise ValueError("Threshold outside permitted range.")

    if (
        not np.isfinite(minimum_margin)
        or not 0 <= minimum_margin <= 1
    ):
        raise ValueError("Invalid probability margin.")

    return thresholds


def prediction_statistics(probabilities):

    probabilities = validate_probabilities(
        probabilities
    )

    predictions = probabilities.argmax(axis=1)

    confidence = probabilities.max(axis=1)

    sorted_probabilities = np.sort(
        probabilities,
        axis=1,
    )

    margins = (
        sorted_probabilities[:, -1]
        - sorted_probabilities[:, -2]
    )

    return predictions, confidence, margins


def acceptance_mask(
    probabilities,
    thresholds,
    minimum_margin=0.0,
):

    thresholds = validate_policy(
        thresholds,
        minimum_margin,
    )

    predictions, confidence, margins = (
        prediction_statistics(probabilities)
    )

    accepted = (
        confidence >= thresholds[predictions]
    ) & (
        margins >= minimum_margin
    )

    return accepted


def route_prediction(
    probabilities,
    thresholds,
    minimum_margin=0.0,
):

    probabilities = np.asarray(
        probabilities,
        dtype=np.float64,
    ).reshape(1, -1)

    predictions, confidence, margins = (
        prediction_statistics(probabilities)
    )

    accepted = acceptance_mask(
        probabilities,
        thresholds,
        minimum_margin,
    )[0]

    severity = CLASS_NAMES[
        int(predictions[0])
    ]

    return {
        "severity": severity,

        "confidence": float(confidence[0]),

        "probability_margin": float(margins[0]),

        "accepted": bool(accepted),

        "status": (
            "accepted"
            if accepted
            else "blocked_uncertain"
        ),

        "route": (
            MODEL_ROUTES[severity]
            if accepted
            else None
        ),

        "manual_selection_required":
            not bool(accepted),
    }


def evaluate_acceptance(probabilities, labels, accepted):

    probabilities = validate_probabilities(
        probabilities
    )

    labels = validate_labels(labels)

    accepted = np.asarray(
        accepted,
        dtype=bool,
    )

    if (
        len(probabilities) != len(labels)
        or accepted.shape != labels.shape
    ):
        raise ValueError("Sample count mismatch.")

    predictions = probabilities.argmax(axis=1)

    correct = predictions == labels

    accepted_count = int(accepted.sum())

    accepted_correct = int(
        (accepted & correct).sum()
    )

    accepted_incorrect = (
        accepted_count - accepted_correct
    )

    bypass_mask = (
        accepted & (predictions == 0)
    )

    bypass_count = int(bypass_mask.sum())

    unsafe_bypass = int(
        (bypass_mask & (labels > 0)).sum()
    )

    heavy_underestimated = int(
        (
            accepted
            & (labels == 3)
            & (predictions < 3)
        ).sum()
    )

    heavy_to_light_or_clean = int(
        (
            accepted
            & (labels == 3)
            & (predictions <= 1)
        ).sum()
    )

    per_class = {}

    for index, name in enumerate(CLASS_NAMES):

        selected = accepted & (
            predictions == index
        )

        count = int(selected.sum())

        class_correct = int(
            (selected & correct).sum()
        )

        actual_count = int(
            (labels == index).sum()
        )

        per_class[name] = {
            "accepted_predictions": count,

            "accepted_correct": class_correct,

            "accepted_precision": (
                class_correct / count
                if count else None
            ),

            "actual_support": actual_count,

            "correct_automatic_route_rate": (
                class_correct / actual_count
                if actual_count else None
            ),
        }

    return {
        "total_images": len(labels),

        "accepted_count": accepted_count,

        "blocked_count": (
            len(labels) - accepted_count
        ),

        "coverage": (
            accepted_count / len(labels)
        ),

        "accepted_correct": accepted_correct,

        "accepted_incorrect": accepted_incorrect,

        "accepted_accuracy": (
            accepted_correct / accepted_count
            if accepted_count else None
        ),

        "blocked_correct": int(
            (~accepted & correct).sum()
        ),

        "blocked_incorrect": int(
            (~accepted & ~correct).sum()
        ),

        "bypass_count": bypass_count,

        "unsafe_bypass_count": unsafe_bypass,

        "unsafe_bypass_rate": (
            unsafe_bypass / bypass_count
            if bypass_count else None
        ),

        "accepted_heavy_underestimation":
            heavy_underestimated,

        "accepted_heavy_to_light_or_clean":
            heavy_to_light_or_clean,

        "per_class": per_class,
    }


def evaluate_policy(
    probabilities,
    labels,
    thresholds,
    minimum_margin=0.0,
):

    accepted = acceptance_mask(
        probabilities,
        thresholds,
        minimum_margin,
    )

    return evaluate_acceptance(
        probabilities,
        labels,
        accepted,
    )


def fit_class_thresholds(
    probabilities,
    labels,
    target_precision=0.85,
    bypass_precision=1.0,
    minimum_margin=0.05,
    minimum_samples=10,
):

    probabilities = validate_probabilities(
        probabilities
    )

    labels = validate_labels(labels)

    if len(probabilities) != len(labels):
        raise ValueError("Sample count mismatch.")

    if not 0 < target_precision <= 1:
        raise ValueError("Invalid precision target.")

    if not 0 < bypass_precision <= 1:
        raise ValueError("Invalid bypass precision target.")

    if minimum_samples < 1:
        raise ValueError("Invalid minimum sample count.")

    validate_policy(
        [0, 0, 0, 0],
        minimum_margin,
    )

    predictions, confidence, margins = (
        prediction_statistics(probabilities)
    )

    grid = np.round(
        np.linspace(0.25, 1.0, 76),
        2,
    )

    thresholds = []

    fitting_details = {}

    for index, name in enumerate(CLASS_NAMES):

        target = (
            bypass_precision
            if index == 0
            else target_precision
        )

        # 1.01 disables automatic acceptance
        # when no feasible threshold is found.

        best_threshold = 1.01

        best_count = 0

        best_precision = None

        for threshold in grid:

            selected = (
                (predictions == index)
                & (confidence >= threshold)
                & (margins >= minimum_margin)
            )

            count = int(selected.sum())

            if count < minimum_samples:
                continue

            precision = float(
                (labels[selected] == index).mean()
            )

            if (
                precision >= target
                and count > best_count
            ):

                best_threshold = float(threshold)

                best_count = count

                best_precision = precision

        thresholds.append(best_threshold)

        fitting_details[name] = {
            "threshold": best_threshold,

            "target_precision": target,

            "fitting_accepted": best_count,

            "fitting_precision": best_precision,

            "automatic_route_enabled":
                best_threshold <= 1.0,
        }

    return {
        "thresholds": thresholds,

        "minimum_margin": minimum_margin,

        "fitting_details": fitting_details,

        "fitting_metrics": evaluate_policy(
            probabilities,
            labels,
            thresholds,
            minimum_margin,
        ),
    }