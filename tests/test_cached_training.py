
"""Tests for cached classifier training."""

import pytest
import torch

from torch import nn

from vision.severity_phase2.ordinal_metrics import (
    calculate_ordinal_metrics,
)

from vision.severity_phase2.ordinal_loss import (
    OrdinalSeverityLoss,
)

from vision.severity_phase2.train_cached import (
    create_cached_loader,
    run_cached_epoch,
)


def test_perfect_ordinal_metrics():

    matrix = torch.eye(
        4,
        dtype=torch.long,
    ) * 10

    metrics = calculate_ordinal_metrics(matrix)

    assert metrics[
        "mean_absolute_severity_error"
    ] == 0

    assert metrics[
        "severe_misclassification_rate"
    ] == 0

    assert metrics[
        "heavy_underestimation_rate"
    ] == 0


def test_adjacent_error():

    matrix = torch.zeros(
        4, 4,
        dtype=torch.long,
    )

    matrix[2, 1] = 10

    metrics = calculate_ordinal_metrics(matrix)

    assert metrics[
        "mean_absolute_severity_error"
    ] == 1

    assert metrics[
        "adjacent_misclassification_rate"
    ] == 1

    assert metrics[
        "severe_misclassification_rate"
    ] == 0


def test_maximum_severity_error():

    matrix = torch.zeros(
        4, 4,
        dtype=torch.long,
    )

    matrix[3, 0] = 10

    metrics = calculate_ordinal_metrics(matrix)

    assert metrics[
        "mean_absolute_severity_error"
    ] == 3

    assert metrics[
        "severe_misclassification_rate"
    ] == 1

    assert metrics[
        "heavy_underestimation_rate"
    ] == 1

    assert metrics[
        "rainy_to_clean_count"
    ] == 10


def test_heavy_underestimation():

    matrix = torch.eye(
        4,
        dtype=torch.long,
    ) * 10

    matrix[3, 0] = 2

    matrix[3, 1] = 3

    matrix[3, 2] = 5

    metrics = calculate_ordinal_metrics(matrix)

    assert metrics[
        "heavy_underestimation_rate"
    ] == pytest.approx(0.5)

    assert metrics[
        "heavy_to_light_or_clean_count"
    ] == 5


def test_underestimation_orientation():

    matrix = torch.zeros(
        4, 4,
        dtype=torch.long,
    )

    matrix[3, 1] = 5

    metrics = calculate_ordinal_metrics(matrix)

    assert metrics[
        "underestimation_count"
    ] == 5

    assert metrics[
        "overestimation_count"
    ] == 0


def test_overestimation_orientation():

    matrix = torch.zeros(
        4, 4,
        dtype=torch.long,
    )

    matrix[1, 3] = 5

    metrics = calculate_ordinal_metrics(matrix)

    assert metrics[
        "underestimation_count"
    ] == 0

    assert metrics[
        "overestimation_count"
    ] == 5


def test_missing_heavy_category():

    matrix = torch.eye(
        4,
        dtype=torch.long,
    )

    matrix[3, 3] = 0

    metrics = calculate_ordinal_metrics(matrix)

    assert metrics[
        "heavy_underestimation_rate"
    ] is None


@pytest.fixture
def payload():

    return {

        "features": torch.randn(8, 576),

        "labels": torch.tensor(

            [0, 1, 2, 3, 0, 1, 2, 3]
        ),
    }


def test_cached_loader_shape(payload):

    loader = create_cached_loader(

        payload,

        batch_size=4,
    )

    features, labels = next(iter(loader))

    assert features.shape == (4, 576)

    assert labels.shape == (4,)


def test_cached_loader_order(payload):

    loader = create_cached_loader(

        payload,

        batch_size=4,

        shuffle=False,
    )

    features, labels = next(iter(loader))

    assert torch.equal(

        features,

        payload["features"][:4],
    )

    assert torch.equal(

        labels,

        payload["labels"][:4],
    )


def test_invalid_batch_size(payload):

    with pytest.raises(ValueError):

        create_cached_loader(

            payload,

            batch_size=0,
        )


class TinyCachedModel(nn.Module):

    def __init__(self):

        super().__init__()

        self.model = nn.Module()

        self.model.features = nn.Linear(
            576, 576
        )

        self.model.classifier = nn.Linear(
            576, 4
        )

        for parameter in (
            self.model.features.parameters()
        ):

            parameter.requires_grad_(False)

    def train(self, mode=True):

        super().train(mode)

        self.model.features.eval()

        return self


def test_cached_training_updates_head(payload):

    model = TinyCachedModel()

    loader = create_cached_loader(
        payload
    )

    optimizer = torch.optim.AdamW(

        model.model.classifier.parameters(),

        lr=1e-3,
    )

    before = (

        model.model.classifier.weight

        .detach().clone()
    )

    metrics = run_cached_epoch(

        model,

        loader,

        OrdinalSeverityLoss(0.5),

        torch.device("cpu"),

        optimizer,
    )

    assert metrics["total_images"] == 8

    assert metrics["loss"] > 0

    assert not torch.equal(

        before,

        model.model.classifier.weight,
    )


def test_cached_validation_preserves_weights(payload):

    model = TinyCachedModel()

    loader = create_cached_loader(
        payload
    )

    before = {

        key: value.clone()

        for key, value
        in model.state_dict().items()
    }

    run_cached_epoch(

        model,

        loader,

        OrdinalSeverityLoss(0.5),

        torch.device("cpu"),
    )

    for key, value in model.state_dict().items():

        assert torch.equal(

            before[key],

            value,
        )


def test_backbone_not_executed(payload):

    model = TinyCachedModel()

    loader = create_cached_loader(
        payload
    )

    calls = []

    hook = model.model.features.register_forward_hook(

        lambda module, inputs, output:
            calls.append(1)
    )

    try:

        run_cached_epoch(

            model,

            loader,

            OrdinalSeverityLoss(0.0),

            torch.device("cpu"),
        )

    finally:

        hook.remove()

    assert calls == []


def test_frozen_weights_preserved(payload):

    model = TinyCachedModel()

    loader = create_cached_loader(
        payload
    )

    before = (

        model.model.features.weight

        .detach().clone()
    )

    optimizer = torch.optim.AdamW(

        model.model.classifier.parameters(),

        lr=1e-3,
    )

    run_cached_epoch(

        model,

        loader,

        OrdinalSeverityLoss(0.5),

        torch.device("cpu"),

        optimizer,
    )

    assert torch.equal(

        before,

        model.model.features.weight,
    )


def test_control_loss_matches_cross_entropy(payload):

    model = TinyCachedModel()

    loader = create_cached_loader(
        payload
    )

    metrics = run_cached_epoch(

        model,

        loader,

        OrdinalSeverityLoss(0.0),

        torch.device("cpu"),
    )

    assert metrics["loss"] == pytest.approx(

        metrics["cross_entropy"]
    )


def test_ordinal_loss_components(payload):

    model = TinyCachedModel()

    loader = create_cached_loader(
        payload
    )

    metrics = run_cached_epoch(

        model,

        loader,

        OrdinalSeverityLoss(0.5),

        torch.device("cpu"),
    )

    expected = (

        metrics["cross_entropy"]

        + 0.5 * metrics["ordinal_penalty"]
    )

    assert metrics["loss"] == pytest.approx(

        expected,

        abs=1e-6,
    )
