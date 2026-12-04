import pytest
import torch

from torch import nn
from torchvision.models import mobilenet_v3_small

from vision.severity_phase2.cache_features import (
    extract_features,
    backbone_fingerprint,
    verify_cache,
)

from vision.severity_phase2.ordinal_loss import (
    OrdinalSeverityLoss,
)


class TestModel(nn.Module):

    __test__ = False

    def __init__(self):

        super().__init__()

        self.model = mobilenet_v3_small(
            weights=None
        )

    def forward(self, images):

        return self.model(images)


def test_feature_shape():

    model = TestModel().eval()

    images = torch.randn(2, 3, 224, 224)

    features = extract_features(
        model,
        images,
    )

    assert features.shape == (2, 576)


def test_cached_inference_equivalence():

    model = TestModel().eval()

    images = torch.randn(2, 3, 224, 224)

    with torch.inference_mode():

        direct = model(images)

        features = extract_features(
            model,
            images,
        )

        cached = model.model.classifier(
            features
        )

    assert torch.allclose(
        direct,
        cached,
        atol=1e-5,
        rtol=1e-4,
    )


def test_training_mode_rejected():

    model = TestModel().train()

    images = torch.randn(1, 3, 224, 224)

    with pytest.raises(RuntimeError):

        extract_features(model, images)


def test_backbone_fingerprint_stable():

    model = TestModel().eval()

    first = backbone_fingerprint(model)

    second = backbone_fingerprint(model)

    assert first == second


def test_backbone_fingerprint_detects_change():

    model = TestModel().eval()

    before = backbone_fingerprint(model)

    with torch.no_grad():

        parameter = next(
            model.model.features.parameters()
        )

        parameter.add_(1)

    after = backbone_fingerprint(model)

    assert before != after


@pytest.fixture
def cache():

    return {
        "split": "train",
        "metadata": {"version": 1},
        "features": torch.randn(4, 576),
        "labels": torch.arange(4),
        "samples": [
            {"severity": name}
            for name in (
                "No Rain",
                "Light",
                "Medium",
                "Heavy",
            )
        ],
    }


def test_valid_cache(cache):

    assert verify_cache(
        cache,
        {"version": 1},
        "train",
    )


def test_cache_metadata_mismatch(cache):

    with pytest.raises(ValueError):

        verify_cache(
            cache,
            {"version": 2},
            "train",
        )


def test_cache_split_mismatch(cache):

    with pytest.raises(ValueError):

        verify_cache(
            cache,
            {"version": 1},
            "validation",
        )


def test_cache_label_mismatch(cache):

    cache["labels"] = torch.tensor(
        [1, 0, 2, 3]
    )

    with pytest.raises(ValueError):

        verify_cache(
            cache,
            {"version": 1},
            "train",
        )


def test_cache_nonfinite_features(cache):

    cache["features"][0, 0] = float("nan")

    with pytest.raises(ValueError):

        verify_cache(
            cache,
            {"version": 1},
            "train",
        )


def test_zero_ordinal_weight():

    logits = torch.randn(8, 4)

    labels = torch.tensor(
        [0, 1, 2, 3, 0, 1, 2, 3]
    )

    criterion = OrdinalSeverityLoss(
        ordinal_weight=0
    )

    expected = nn.CrossEntropyLoss()(
        logits,
        labels,
    )

    assert torch.allclose(
        criterion(logits, labels),
        expected,
    )


def test_ordinal_distance_penalty():

    criterion = OrdinalSeverityLoss()

    labels = torch.tensor([3])

    near_logits = torch.tensor([
        [-10.0, -10.0, 10.0, -10.0]
    ])

    far_logits = torch.tensor([
        [10.0, -10.0, -10.0, -10.0]
    ])

    near = criterion.components(
        near_logits,
        labels,
    )["ordinal_penalty"]

    far = criterion.components(
        far_logits,
        labels,
    )["ordinal_penalty"]

    assert far > near


def test_ordinal_loss_gradient():

    logits = torch.randn(
        8, 4,
        requires_grad=True,
    )

    labels = torch.tensor(
        [0, 1, 2, 3, 0, 1, 2, 3]
    )

    criterion = OrdinalSeverityLoss()

    loss = criterion(logits, labels)

    loss.backward()

    assert logits.grad is not None

    assert torch.isfinite(logits.grad).all()

    assert logits.grad.norm() > 0


def test_invalid_ordinal_weight():

    with pytest.raises(ValueError):

        OrdinalSeverityLoss(-0.5)


def test_invalid_severity_label():

    criterion = OrdinalSeverityLoss()

    with pytest.raises(ValueError):

        criterion(
            torch.randn(1, 4),
            torch.tensor([4]),
        )


def test_perfect_prediction_low_penalty():

    criterion = OrdinalSeverityLoss()

    logits = torch.tensor([
        [-20.0, -20.0, -20.0, 20.0]
    ])

    labels = torch.tensor([3])

    penalty = criterion.components(
        logits,
        labels,
    )["ordinal_penalty"]

    assert penalty.item() < 1e-6