
"""Evaluation metrics for four-class rain severity."""

import torch

from vision.severity_phase2.dataset import (
    CLASS_NAMES,
    NUM_CLASSES,
)


def confusion_matrix(logits, labels):

    if logits.ndim != 2:

        raise ValueError(
            "Expected two-dimensional logits."
        )

    if logits.shape[1] != NUM_CLASSES:

        raise ValueError(
            "Expected four output classes."
        )

    if labels.ndim != 1:

        raise ValueError(
            "Expected one-dimensional labels."
        )

    if len(logits) != len(labels):

        raise ValueError(
            "Logit and label counts differ."
        )

    if labels.dtype != torch.long:

        raise ValueError(
            "Labels must have torch.long dtype."
        )

    if not torch.isfinite(logits).all():

        raise ValueError(
            "Non-finite logits detected."
        )

    if (
        (labels < 0).any()
        or (labels >= NUM_CLASSES).any()
    ):

        raise ValueError(
            "Invalid class index."
        )

    predictions = logits.argmax(dim=1)

    encoded = (
        labels * NUM_CLASSES
        + predictions
    )

    matrix = torch.bincount(
        encoded,
        minlength=NUM_CLASSES ** 2,
    )

    return matrix.reshape(
        NUM_CLASSES,
        NUM_CLASSES,
    ).cpu()


def safe_divide(numerator, denominator):

    if denominator == 0:

        return 0.0

    return float(
        numerator / denominator
    )


def calculate_metrics(matrix):

    matrix = torch.as_tensor(
        matrix
    ).cpu()

    if matrix.shape != (
        NUM_CLASSES,
        NUM_CLASSES,
    ):

        raise ValueError(
            "Expected a 4 x 4 confusion matrix."
        )

    if (
        not torch.isfinite(matrix).all()
        or (matrix < 0).any()
        or (matrix != matrix.round()).any()
    ):

        raise ValueError(
            "Invalid confusion matrix values."
        )

    matrix = matrix.long()

    total = int(
        matrix.sum().item()
    )

    if total == 0:

        raise ValueError(
            "Cannot evaluate an empty matrix."
        )

    correct = int(
        matrix.diag().sum().item()
    )

    per_class = {}

    for index, name in enumerate(
        CLASS_NAMES
    ):

        true_positive = int(
            matrix[index, index].item()
        )

        actual_count = int(
            matrix[index].sum().item()
        )

        predicted_count = int(
            matrix[:, index].sum().item()
        )

        precision = safe_divide(
            true_positive,
            predicted_count,
        )

        recall = safe_divide(
            true_positive,
            actual_count,
        )

        f1 = safe_divide(

            2 * precision * recall,

            precision + recall,
        )

        per_class[name] = {

            "precision": precision,

            "recall": recall,

            "f1": f1,

            "support": actual_count,

            "predicted_count": predicted_count,
        }

    macro_precision = sum(

        value["precision"]

        for value in per_class.values()

    ) / NUM_CLASSES

    macro_recall = sum(

        value["recall"]

        for value in per_class.values()

    ) / NUM_CLASSES

    macro_f1 = sum(

        value["f1"]

        for value in per_class.values()

    ) / NUM_CLASSES

    return {

        "total_images": total,

        "correct_predictions": correct,

        "incorrect_predictions":
            total - correct,

        "accuracy": safe_divide(
            correct,
            total,
        ),

        "macro_precision": macro_precision,

        "macro_recall": macro_recall,

        "macro_f1": macro_f1,

        "class_order": list(CLASS_NAMES),

        "confusion_matrix": matrix.tolist(),

        "per_class": per_class,
    }
