
"""Tests for hierarchical severity classification."""

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

from torchvision.models import mobilenet_v3_small

from vision.severity_phase2.hierarchical_model import (
    joint_probabilities,
    joint_log_probabilities,
    hierarchical_loss,
    HierarchicalHead,
    HierarchicalSeverityModel,
)

from vision.severity_phase2.train_hierarchical import (
    binary_metrics,
    run_epoch,
)

from vision.severity_phase2.train_cached import (
    create_cached_loader,
)


@pytest.fixture
def classifier():

    model = mobilenet_v3_small(
        weights=None
    )

    model.classifier[-1] = nn.Linear(
        1024,
        4,
    )

    return model.classifier


def test_joint_probability_shape():

    probabilities = joint_probabilities(
        torch.randn(4, 2),
        torch.randn(4, 3),
    )

    assert probabilities.shape == (4, 4)


def test_probability_sum():

    probabilities = joint_probabilities(
        torch.randn(8, 2),
        torch.randn(8, 3),
    )

    assert torch.allclose(
        probabilities.sum(dim=1),
        torch.ones(8),
    )


def test_known_joint_probabilities():

    rain = torch.log(
        torch.tensor([[0.1, 0.9]])
    )

    severity = torch.log(
        torch.tensor([[0.2, 0.5, 0.3]])
    )

    result = joint_probabilities(
        rain,
        severity,
    )

    expected = torch.tensor([
        [0.1, 0.18, 0.45, 0.27]
    ])

    assert torch.allclose(
        result,
        expected,
        atol=1e-6,
    )


def test_log_probability_equivalence():

    rain = torch.randn(4, 2)

    severity = torch.randn(4, 3)

    direct = joint_probabilities(
        rain,
        severity,
    )

    log_based = joint_log_probabilities(
        rain,
        severity,
    ).exp()

    assert torch.allclose(
        direct,
        log_based,
        atol=1e-6,
    )


def test_invalid_rain_shape():

    with pytest.raises(ValueError):

        joint_probabilities(
            torch.randn(4, 4),
            torch.randn(4, 3),
        )


def test_invalid_severity_shape():

    with pytest.raises(ValueError):

        joint_probabilities(
            torch.randn(4, 2),
            torch.randn(4, 4),
        )


def test_batch_size_mismatch():

    with pytest.raises(ValueError):

        joint_probabilities(
            torch.randn(4, 2),
            torch.randn(3, 3),
        )


def test_hierarchical_loss_equivalence():

    rain = torch.randn(4, 2)

    severity = torch.randn(4, 3)

    labels = torch.tensor(
        [0, 1, 2, 3]
    )

    result = hierarchical_loss(
        rain,
        severity,
        labels,
    )["total_loss"]

    expected = F.nll_loss(
        joint_log_probabilities(rain, severity),
        labels,
    )

    assert torch.allclose(
        result,
        expected,
        atol=1e-6,
    )


def test_all_clean_batch():

    result = hierarchical_loss(
        torch.randn(4, 2),
        torch.randn(4, 3),
        torch.zeros(4, dtype=torch.long),
    )

    assert result["rainy_count"] == 0

    assert result["severity_loss"].item() == 0

    assert torch.isfinite(
        result["total_loss"]
    )


def test_all_rainy_batch():

    result = hierarchical_loss(
        torch.randn(4, 2),
        torch.randn(4, 3),
        torch.tensor([1, 2, 3, 1]),
    )

    assert result["rainy_count"] == 4


def test_invalid_labels():

    with pytest.raises(ValueError):

        hierarchical_loss(
            torch.randn(2, 2),
            torch.randn(2, 3),
            torch.tensor([0, 4]),
        )


def test_gradients_reach_both_heads():

    rain = torch.randn(
        4, 2,
        requires_grad=True,
    )

    severity = torch.randn(
        4, 3,
        requires_grad=True,
    )

    loss = hierarchical_loss(
        rain,
        severity,
        torch.tensor([0, 1, 2, 3]),
    )["total_loss"]

    loss.backward()

    assert rain.grad.norm() > 0

    assert severity.grad.norm() > 0


def test_clean_images_do_not_supervise_intensity():

    rain = torch.randn(
        4, 2,
        requires_grad=True,
    )

    severity = torch.randn(
        4, 3,
        requires_grad=True,
    )

    loss = hierarchical_loss(
        rain,
        severity,
        torch.tensor([0, 1, 2, 3]),
    )["total_loss"]

    loss.backward()

    assert torch.equal(
        severity.grad[0],
        torch.zeros(3),
    )


def test_head_output_dimensions(classifier):

    head = HierarchicalHead(
        classifier
    )

    rain, severity = head(
        torch.randn(4, 576)
    )

    assert rain.shape == (4, 2)

    assert severity.shape == (4, 3)


def test_hidden_weights_preserved(classifier):

    head = HierarchicalHead(
        classifier
    )

    assert torch.equal(
        classifier[0].weight,
        head.rain_head[0].weight,
    )

    assert torch.equal(
        classifier[0].weight,
        head.severity_head[0].weight,
    )


def test_heads_independent(classifier):

    head = HierarchicalHead(
        classifier
    )

    assert (
        head.rain_head[0].weight.data_ptr()
        != head.severity_head[0].weight.data_ptr()
    )


def test_original_classifier_unchanged(classifier):

    original = {
        key: value.clone()
        for key, value in classifier.state_dict().items()
    }

    HierarchicalHead(classifier)

    for key, value in classifier.state_dict().items():

        assert torch.equal(
            value,
            original[key],
        )


class TestWrapper(nn.Module):

    __test__ = False

    def __init__(self):

        super().__init__()

        self.model = mobilenet_v3_small(
            weights=None
        )

        self.model.classifier[-1] = nn.Linear(
            1024,
            4,
        )


def test_complete_model_output():

    model = HierarchicalSeverityModel(
        TestWrapper()
    ).eval()

    with torch.inference_mode():

        result = model(
            torch.randn(2, 3, 64, 64)
        )

    assert result.shape == (2, 4)

    assert torch.allclose(
        result.exp().sum(dim=1),
        torch.ones(2),
        atol=1e-6,
    )


def test_backbone_remains_frozen():

    model = HierarchicalSeverityModel(
        TestWrapper()
    )

    model.train()

    assert not model.backbone.training

    assert all(
        not parameter.requires_grad
        for parameter in model.backbone.parameters()
    )


def test_binary_metrics():

    matrix = [
        [102, 3, 3, 2],
        [6, 68, 18, 18],
        [5, 34, 33, 38],
        [3, 26, 15, 66],
    ]

    result = binary_metrics(matrix)

    assert result["accuracy"] == pytest.approx(
        0.95
    )

    assert result["rainy_to_clean"] == 14

    assert result["confusion_matrix"] == [
        [102, 8],
        [14, 316],
    ]


def test_cached_hierarchical_training(classifier):

    head = HierarchicalHead(
        classifier
    )

    loader = create_cached_loader(
        {
            "features": torch.randn(8, 576),

            "labels": torch.tensor(
                [0, 1, 2, 3, 0, 1, 2, 3]
            ),
        },
        batch_size=4,
    )

    optimizer = torch.optim.AdamW(
        head.parameters(),
        lr=1e-3,
    )

    before = (
        head.rain_head[-1].weight.detach().clone()
    )

    result = run_epoch(
        head,
        loader,
        torch.device("cpu"),
        hierarchical=True,
        optimizer=optimizer,
    )

    assert result["total_images"] == 8

    assert not torch.equal(
        before,
        head.rain_head[-1].weight,
    )


def test_cached_validation_preserves_parameters(classifier):

    head = HierarchicalHead(
        classifier
    )

    loader = create_cached_loader(
        {
            "features": torch.randn(4, 576),

            "labels": torch.tensor([0, 1, 2, 3]),
        }
    )

    original = {
        name: value.clone()
        for name, value in head.state_dict().items()
    }

    run_epoch(
        head,
        loader,
        torch.device("cpu"),
        hierarchical=True,
    )

    for name, value in head.state_dict().items():

        assert torch.equal(
            value,
            original[name],
        )
