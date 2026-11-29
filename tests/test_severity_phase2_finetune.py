
"""Tests for selective backbone fine-tuning."""

import pytest
import torch
import torch.nn as nn

from torchvision.models import mobilenet_v3_small

from vision.severity_phase2.fine_tune import (
    configure_fine_tuning,
    set_training_mode,
    create_optimizer,
    snapshot_protected_state,
    verify_protected_state,
    snapshot_trainable_backbone,
    backbone_has_changed,
)


class TinyWrapper(nn.Module):

    def __init__(self):

        super().__init__()

        self.model = mobilenet_v3_small(
            weights=None
        )

        self.model.classifier[3] = nn.Linear(
            1024,
            4,
        )

        self.backbone_frozen = True

    def forward(self, images):
        return self.model(images)


@pytest.fixture
def model():

    return TinyWrapper()


def test_selective_unfreezing(model):

    configure_fine_tuning(model, 2)

    blocks = list(
        model.model.features.children()
    )

    for block in blocks[:-2]:

        assert all(
            not parameter.requires_grad
            for parameter in block.parameters()
        )

    assert any(
        parameter.requires_grad
        for block in blocks[-2:]
        for parameter in block.parameters()
    )


def test_classifier_trainable(model):

    configure_fine_tuning(model, 2)

    assert all(
        parameter.requires_grad
        for parameter in model.model.classifier.parameters()
    )


def test_invalid_unfreeze_count(model):

    with pytest.raises(ValueError):

        configure_fine_tuning(model, 0)


def test_full_unfreeze_rejected(model):

    count = len(model.model.features)

    with pytest.raises(ValueError):

        configure_fine_tuning(model, count)


def test_batchnorm_parameters_frozen(model):

    configure_fine_tuning(model, 2)

    for module in model.model.features.modules():

        if isinstance(
            module,
            nn.modules.batchnorm._BatchNorm,
        ):

            assert all(
                not parameter.requires_grad
                for parameter in module.parameters()
            )


def test_batchnorm_eval_mode(model):

    configure_fine_tuning(model, 2)

    set_training_mode(model, True)

    assert model.training

    for module in model.model.features.modules():

        if isinstance(
            module,
            nn.modules.batchnorm._BatchNorm,
        ):

            assert not module.training


def test_validation_mode(model):

    configure_fine_tuning(model, 2)

    set_training_mode(model, False)

    assert not model.training

    assert not model.model.classifier.training


def test_optimizer_learning_rates(model):

    configure_fine_tuning(model, 2)

    optimizer = create_optimizer(
        model,
        backbone_lr=1e-5,
        classifier_lr=5e-5,
    )

    assert len(optimizer.param_groups) == 2

    assert optimizer.param_groups[0]["lr"] == 1e-5

    assert optimizer.param_groups[1]["lr"] == 5e-5


def test_optimizer_excludes_frozen_parameters(model):

    configure_fine_tuning(model, 2)

    optimizer = create_optimizer(model)

    optimized = {

        id(parameter)

        for group in optimizer.param_groups

        for parameter in group["params"]
    }

    frozen = {

        id(parameter)

        for parameter in model.parameters()

        if not parameter.requires_grad
    }

    assert not optimized & frozen


def test_invalid_learning_rate(model):

    configure_fine_tuning(model, 2)

    with pytest.raises(ValueError):

        create_optimizer(
            model,
            backbone_lr=-1,
        )


def test_protected_state_unchanged(model):

    configure_fine_tuning(model, 2)

    original = snapshot_protected_state(model)

    verify_protected_state(
        model,
        original,
    )


def test_protected_parameter_change_detected(model):

    configure_fine_tuning(model, 2)

    original = snapshot_protected_state(model)

    parameter = next(
        parameter
        for parameter in model.model.features.parameters()
        if not parameter.requires_grad
    )

    with torch.no_grad():

        parameter.add_(1)

    with pytest.raises(RuntimeError):

        verify_protected_state(
            model,
            original,
        )


def test_trainable_backbone_change_detected(model):

    configure_fine_tuning(model, 2)

    original = snapshot_trainable_backbone(model)

    assert not backbone_has_changed(
        model,
        original,
    )

    parameter = next(
        parameter
        for parameter in model.model.features.parameters()
        if parameter.requires_grad
    )

    with torch.no_grad():

        parameter.add_(1)

    assert backbone_has_changed(
        model,
        original,
    )


def test_optimizer_update_protection(model):

    configure_fine_tuning(model, 2)

    set_training_mode(model, True)

    protected = snapshot_protected_state(model)

    trainable = snapshot_trainable_backbone(model)

    optimizer = create_optimizer(model)

    images = torch.randn(2, 3, 64, 64)

    labels = torch.tensor([1, 3])

    optimizer.zero_grad(set_to_none=True)

    logits = model(images)

    loss = nn.CrossEntropyLoss()(
        logits,
        labels,
    )

    loss.backward()

    optimizer.step()

    verify_protected_state(
        model,
        protected,
    )

    assert backbone_has_changed(
        model,
        trainable,
    )
