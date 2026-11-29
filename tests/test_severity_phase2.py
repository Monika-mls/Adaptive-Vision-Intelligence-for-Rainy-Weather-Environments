"""Phase II four-class severity tests."""

import pytest
import torch

from PIL import Image

from vision.severity.model import create_severity_model

from vision.severity_phase2.dataset import (
    CLASS_NAMES,
    CLASS_TO_INDEX,
    NUM_CLASSES,
    resolve_image_path,
    create_four_class_dataloader,
)

from vision.severity_phase2 import model as phase2_model

from vision.severity_phase2.model import (
    create_four_class_model,
    parameter_summary,
)


@pytest.fixture(scope="module")
def temporary_checkpoint(tmp_path_factory):

    directory = tmp_path_factory.mktemp(
        "phase2_checkpoint"
    )

    path = directory / "binary.pt"

    binary_model = create_severity_model(
        pretrained=False,
        freeze_backbone=True,
        device="cpu",
    )

    torch.save(
        {
            "epoch": 8,

            "model_state_dict":
                binary_model.state_dict(),

            "classes": ["Light", "Heavy"],

            "architecture":
                "mobilenet_v3_small",

            "preprocessing":
                "IMAGENET1K_V1",

            "best_macro_f1": 0.5,
        },

        path,
    )

    return path


@pytest.fixture(scope="module")
def model(temporary_checkpoint):

    # Use an artificial local checkpoint for tests.
    # Never modify the real Phase I checkpoint.

    with pytest.MonkeyPatch.context() as patch:

        patch.setattr(
            phase2_model,
            "BASELINE_SHA256",
            phase2_model.sha256_file(
                temporary_checkpoint
            ),
        )

        return create_four_class_model(
            source_checkpoint=temporary_checkpoint,
            device="cpu",
        )


def test_class_names():

    assert CLASS_NAMES == (
        "No Rain",
        "Light",
        "Medium",
        "Heavy",
    )


def test_class_mapping():

    assert CLASS_TO_INDEX == {

        "No Rain": 0,

        "Light": 1,

        "Medium": 2,

        "Heavy": 3,
    }


def test_number_of_classes():

    assert NUM_CLASSES == 4


def test_valid_image_path(tmp_path):

    path = tmp_path / "sample.png"

    Image.new(
        "RGB",
        (32, 32),
    ).save(path)

    result = resolve_image_path(
        tmp_path,
        "sample.png",
    )

    assert result == path.resolve()


def test_missing_image_path(tmp_path):

    with pytest.raises(FileNotFoundError):

        resolve_image_path(
            tmp_path,
            "missing.png",
        )


def test_unsafe_relative_path(tmp_path):

    with pytest.raises(ValueError):

        resolve_image_path(
            tmp_path,
            "../outside.png",
        )


def test_unsafe_absolute_path(tmp_path):

    with pytest.raises(ValueError):

        resolve_image_path(
            tmp_path,
            str(tmp_path / "sample.png"),
        )


def test_invalid_batch_size():

    with pytest.raises(ValueError):

        create_four_class_dataloader(
            batch_size=0,
        )


def test_output_layer(model):

    assert (
        model.model.classifier[3].out_features
        == 4
    )


def test_backbone_frozen(model):

    assert all(

        not parameter.requires_grad

        for parameter
        in model.model.features.parameters()
    )


def test_classifier_trainable(model):

    assert all(

        parameter.requires_grad

        for parameter
        in model.model.classifier.parameters()
    )


def test_frozen_backbone_eval_mode(model):

    model.train()

    assert model.training

    assert not model.model.features.training

    assert model.model.classifier.training


def test_forward_shape(model):

    model.eval()

    images = torch.randn(
        2, 3, 64, 64
    )

    with torch.inference_mode():

        logits = model(images)

    assert logits.shape == (2, 4)

    assert torch.isfinite(logits).all()


def test_probability_shape(model):

    images = torch.randn(
        2, 3, 64, 64
    )

    probabilities = model.predict_proba(
        images
    )

    assert probabilities.shape == (2, 4)


def test_probability_sum(model):

    images = torch.randn(
        2, 3, 64, 64
    )

    probabilities = model.predict_proba(
        images
    )

    assert torch.allclose(

        probabilities.sum(dim=1),

        torch.ones(2),

        atol=1e-6,
    )


def test_training_mode_restored(model):

    model.train()

    images = torch.randn(
        1, 3, 64, 64
    )

    model.predict_proba(images)

    assert model.training

    assert not model.model.features.training


def test_parameter_summary(model):

    summary = parameter_summary(model)

    assert summary["total_parameters"] > 0

    assert summary["trainable_parameters"] > 0

    assert summary["frozen_parameters"] > 0

    assert summary["total_parameters"] == (

        summary["trainable_parameters"]

        + summary["frozen_parameters"]
    )


def test_source_metadata(model):

    assert model.source_metadata[
        "source_epoch"
    ] == 8

    assert model.source_metadata[
        "classes"
    ] == list(CLASS_NAMES)


def test_invalid_checkpoint_hash(
    temporary_checkpoint,
    monkeypatch,
):

    monkeypatch.setattr(

        phase2_model,

        "BASELINE_SHA256",

        "invalid_hash",
    )

    with pytest.raises(
        ValueError,
        match="fingerprint",
    ):

        create_four_class_model(
            source_checkpoint=temporary_checkpoint,
        )


def test_missing_checkpoint(tmp_path):

    with pytest.raises(FileNotFoundError):

        create_four_class_model(
            source_checkpoint=(
                tmp_path / "missing.pt"
            )
        )


def test_transferred_backbone(
    model,
    temporary_checkpoint,
):

    checkpoint = torch.load(

        temporary_checkpoint,

        map_location="cpu",

        weights_only=True,
    )

    original_state = checkpoint[
        "model_state_dict"
    ]

    transferred_state = model.state_dict()

    for key, original_value in original_state.items():

        if key.startswith("model.features."):

            assert torch.equal(

                original_value,

                transferred_state[key],
            )