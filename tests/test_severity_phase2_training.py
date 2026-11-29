
"""Tests for Phase II classifier training."""

import json

import pytest
import torch

from torch import nn
from torch.utils.data import (
    TensorDataset,
    DataLoader,
)

from vision.severity_phase2.metrics import (
    confusion_matrix,
    calculate_metrics,
    safe_divide,
)

from vision.severity_phase2.train import (
    TrainConfig,
    EarlyStopping,
    validate_config,
    atomic_save_checkpoint,
    atomic_write_text,
    write_json,
    save_history,
    run_epoch,
    verify_frozen_backbone,
)


def test_correct_confusion_matrix():

    logits = torch.eye(4)

    labels = torch.arange(4)

    matrix = confusion_matrix(
        logits,
        labels,
    )

    assert torch.equal(

        matrix,

        torch.eye(
            4,
            dtype=torch.long,
        ),
    )


def test_confusion_matrix_orientation():

    logits = torch.tensor([

        [0.0, 5.0, 0.0, 0.0],

        [0.0, 0.0, 5.0, 0.0],
    ])

    labels = torch.tensor([0, 3])

    matrix = confusion_matrix(

        logits,

        labels,
    )

    assert matrix[0, 1] == 1

    assert matrix[3, 2] == 1

    assert matrix.sum() == 2


def test_invalid_logit_dimensions():

    with pytest.raises(ValueError):

        confusion_matrix(

            torch.randn(2, 2),

            torch.tensor([0, 1]),
        )


def test_invalid_label():

    with pytest.raises(ValueError):

        confusion_matrix(

            torch.randn(2, 4),

            torch.tensor([0, 4]),
        )


def test_nonfinite_logits():

    logits = torch.zeros(1, 4)

    logits[0, 0] = float("nan")

    with pytest.raises(ValueError):

        confusion_matrix(

            logits,

            torch.tensor([0]),
        )


def test_perfect_metrics():

    matrix = torch.eye(

        4,

        dtype=torch.long,
    ) * 10

    metrics = calculate_metrics(matrix)

    assert metrics["accuracy"] == 1

    assert metrics["macro_f1"] == 1

    assert metrics["correct_predictions"] == 40


def test_all_predictions_incorrect():

    matrix = torch.tensor([

        [0, 10, 0, 0],

        [0, 0, 10, 0],

        [0, 0, 0, 10],

        [10, 0, 0, 0],
    ])

    metrics = calculate_metrics(matrix)

    assert metrics["accuracy"] == 0

    assert metrics["macro_f1"] == 0


def test_safe_division():

    assert safe_divide(10, 0) == 0

    assert safe_divide(1, 2) == 0.5


def test_empty_confusion_matrix():

    with pytest.raises(ValueError):

        calculate_metrics(

            torch.zeros(4, 4)
        )


def test_negative_confusion_matrix():

    matrix = torch.eye(4)

    matrix[0, 0] = -1

    with pytest.raises(ValueError):

        calculate_metrics(matrix)


def test_early_stopping_initial_improvement():

    stopper = EarlyStopping()

    improved, stop = stopper.step(

        0.5,

        1,
    )

    assert improved

    assert not stop

    assert stopper.best_epoch == 1


def test_early_stopping_patience():

    stopper = EarlyStopping(

        patience=2
    )

    stopper.step(0.7, 1)

    _, stop = stopper.step(0.6, 2)

    assert not stop

    _, stop = stopper.step(0.65, 3)

    assert stop


def test_early_stopping_reset():

    stopper = EarlyStopping(

        patience=3
    )

    stopper.step(0.5, 1)

    stopper.step(0.4, 2)

    stopper.step(0.7, 3)

    assert stopper.counter == 0

    assert stopper.best_epoch == 3


def test_small_improvement_preserves_best():

    stopper = EarlyStopping(

        min_delta=0.001
    )

    stopper.step(0.5, 1)

    improved, _ = stopper.step(

        0.5001,

        2,
    )

    assert improved

    assert stopper.best == 0.5001

    assert stopper.best_epoch == 2

    assert stopper.counter == 1


def test_early_stopping_state_restoration():

    original = EarlyStopping()

    original.step(0.6, 1)

    original.step(0.5, 2)

    restored = EarlyStopping()

    restored.load_state_dict(

        original.state_dict()
    )

    assert (

        restored.state_dict()

        == original.state_dict()
    )


def test_invalid_early_stopping_score():

    stopper = EarlyStopping()

    with pytest.raises(ValueError):

        stopper.step(float("nan"), 1)


def test_default_configuration():

    assert validate_config(

        TrainConfig()
    )


def test_invalid_batch_size():

    config = TrainConfig(

        batch_size=0
    )

    with pytest.raises(ValueError):

        validate_config(config)


def test_invalid_learning_rate():

    config = TrainConfig(

        learning_rate=-0.01
    )

    with pytest.raises(ValueError):

        validate_config(config)


def test_unsafe_checkpoint_directory():

    from pathlib import Path

    config = TrainConfig(

        output_dir=Path(
            "checkpoints/severity"
        )
    )

    with pytest.raises(ValueError):

        validate_config(config)


def test_atomic_checkpoint_save(tmp_path):

    path = tmp_path / "checkpoint.pt"

    atomic_save_checkpoint(

        path,

        {"epoch": 1},
    )

    checkpoint = torch.load(

        path,

        map_location="cpu",

        weights_only=True,
    )

    assert checkpoint["epoch"] == 1

    atomic_save_checkpoint(

        path,

        {"epoch": 2},
    )

    checkpoint = torch.load(

        path,

        map_location="cpu",

        weights_only=True,
    )

    assert checkpoint["epoch"] == 2

    assert list(
        tmp_path.glob("*.tmp")
    ) == []


def test_atomic_text_write(tmp_path):

    path = tmp_path / "report.txt"

    atomic_write_text(

        path,

        "first",
    )

    atomic_write_text(

        path,

        "second",
    )

    assert path.read_text() == "second"


def test_json_report(tmp_path):

    path = tmp_path / "report.json"

    write_json(

        path,

        {"accuracy": 0.75},
    )

    data = json.loads(
        path.read_text()
    )

    assert data["accuracy"] == 0.75


def test_save_history(tmp_path):

    metrics = {

        "loss": 0.8,

        "accuracy": 0.7,

        "macro_f1": 0.68,

        "elapsed_seconds": 10.0,
    }

    history = [{

        "epoch": 1,

        "training": metrics,

        "validation": metrics,

        "peak_gpu_allocated_mib": None,
    }]

    save_history(

        tmp_path,

        history,
    )

    assert (
        tmp_path / "history.jsonl"
    ).is_file()

    assert (
        tmp_path / "training_curves.csv"
    ).is_file()


class TinyClassifier(nn.Module):

    """
    Small artificial model for training-loop tests.

    No MobileNet download or real dataset required.
    """

    def __init__(self):

        super().__init__()

        self.model = nn.Module()

        self.model.features = nn.Linear(
            8,
            8,
        )

        self.model.classifier = nn.Linear(
            8,
            4,
        )

        for parameter in (
            self.model.features.parameters()
        ):

            parameter.requires_grad_(False)

    def train(self, mode=True):

        super().train(mode)

        self.model.features.eval()

        return self

    def forward(self, images):

        features = (
            self.model.features(images)
        )

        return self.model.classifier(
            features
        )


def test_training_epoch():

    model = TinyClassifier()

    loader = DataLoader(

        TensorDataset(

            torch.randn(8, 8),

            torch.tensor(
                [0, 1, 2, 3, 0, 1, 2, 3]
            ),
        ),

        batch_size=4,
    )

    optimizer = torch.optim.AdamW(

        model.model.classifier.parameters(),

        lr=1e-3,
    )

    before = (

        model.model.classifier.weight

        .detach().clone()
    )

    metrics = run_epoch(

        model=model,

        loader=loader,

        criterion=nn.CrossEntropyLoss(),

        device=torch.device("cpu"),

        epoch=1,

        optimizer=optimizer,
    )

    assert metrics["total_images"] == 8

    assert metrics["loss"] > 0

    assert not torch.equal(

        before,

        model.model.classifier.weight,
    )


def test_validation_does_not_update_weights():

    model = TinyClassifier()

    loader = DataLoader(

        TensorDataset(

            torch.randn(4, 8),

            torch.tensor([0, 1, 2, 3]),
        ),

        batch_size=4,
    )

    original = {

        key: value.clone()

        for key, value in (
            model.state_dict().items()
        )
    }

    metrics = run_epoch(

        model=model,

        loader=loader,

        criterion=nn.CrossEntropyLoss(),

        device=torch.device("cpu"),

        epoch=1,

        optimizer=None,
    )

    assert metrics["total_images"] == 4

    for key, value in (
        model.state_dict().items()
    ):

        assert torch.equal(

            value,

            original[key],
        )


def test_frozen_backbone_verification():

    model = TinyClassifier()

    original = {

        key: value.clone()

        for key, value in (
            model.model.features.state_dict().items()
        )
    }

    verify_frozen_backbone(

        model,

        original,
    )

    with torch.no_grad():

        model.model.features.weight.add_(1)

    with pytest.raises(RuntimeError):

        verify_frozen_backbone(

            model,

            original,
        )
