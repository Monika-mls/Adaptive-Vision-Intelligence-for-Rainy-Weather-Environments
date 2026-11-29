
"""Tests for full Medium Rain dataset preparation."""

from collections import Counter
from copy import deepcopy

import pytest

from vision.severity_phase2.generate_medium_dataset import (
    ALPHAS,
    get_triplets_for_split,
    assign_alphas,
    write_csv,
)


def make_record(
    image_id,
    severity,
    split="train",
    group=None,
):

    return {

        "scene_group_id": (
            group or f"scene_{image_id}"
        ),

        "image_id": str(image_id),

        "severity": severity,

        "split": split,
    }


def make_triplet(
    image_id,
    split="train",
    group=None,
):

    return [

        make_record(
            image_id,
            severity,
            split,
            group,
        )

        for severity in (
            "No Rain",
            "Light",
            "Heavy",
        )
    ]


def test_training_triplets():

    records = (

        make_triplet("1", "train")

        + make_triplet("2", "validation")
    )

    groups = get_triplets_for_split(
        records,
        "train",
    )

    assert len(groups) == 1

    assert groups[0]["Light"][
        "image_id"
    ] == "1"


def test_validation_triplets():

    records = (

        make_triplet("1", "train")

        + make_triplet("2", "validation")
    )

    groups = get_triplets_for_split(
        records,
        "validation",
    )

    assert len(groups) == 1

    assert groups[0]["Light"][
        "image_id"
    ] == "2"


def test_validation_split_preserved():

    records = make_triplet(
        "1",
        "validation",
    )

    groups = get_triplets_for_split(
        records,
        "validation",
    )

    assert all(

        record["split"] == "validation"

        for record in groups[0].values()
    )


def test_original_records_unchanged():

    records = make_triplet(
        "1",
        "validation",
    )

    before = deepcopy(records)

    get_triplets_for_split(
        records,
        "validation",
    )

    assert records == before


def test_invalid_split():

    with pytest.raises(ValueError):

        get_triplets_for_split(
            [],
            "test",
        )


def test_incomplete_triplet():

    records = [

        make_record(
            "1",
            "Light",
        ),

        make_record(
            "1",
            "Heavy",
        ),
    ]

    assert get_triplets_for_split(
        records,
        "train",
    ) == []


def test_no_cross_split_mixing():

    records = [

        make_record(
            "1",
            "Light",
            "train",
        ),

        make_record(
            "1",
            "Heavy",
            "validation",
        ),

        make_record(
            "1",
            "No Rain",
            "train",
        ),
    ]

    assert get_triplets_for_split(
        records,
        "train",
    ) == []

    assert get_triplets_for_split(
        records,
        "validation",
    ) == []


def test_one_triplet_per_linked_group():

    records = (

        make_triplet(
            "1",
            group="linked",
        )

        + make_triplet(
            "2",
            group="linked",
        )
    )

    groups = get_triplets_for_split(
        records,
        "train",
    )

    assert len(groups) == 1


@pytest.fixture
def groups():

    records = []

    for image_id in range(12):

        records.extend(
            make_triplet(image_id)
        )

    return get_triplets_for_split(
        records,
        "train",
    )


def test_alpha_assignments(groups):

    assignments = assign_alphas(groups)

    assert len(assignments) == len(groups)

    assert all(

        alpha in ALPHAS

        for _, alpha in assignments
    )


def test_balanced_alpha_distribution(groups):

    assignments = assign_alphas(groups)

    counts = Counter(

        alpha

        for _, alpha in assignments
    )

    assert counts == {

        0.35: 4,

        0.50: 4,

        0.65: 4,
    }


def test_reproducible_assignments(groups):

    first = assign_alphas(
        groups,
        seed=42,
    )

    second = assign_alphas(
        groups,
        seed=42,
    )

    assert first == second


def test_assignment_input_unchanged(groups):

    before = deepcopy(groups)

    assign_alphas(groups)

    assert groups == before


def test_unique_scene_assignment(groups):

    assignments = assign_alphas(groups)

    scene_ids = [

        group["Light"]["scene_group_id"]

        for group, _ in assignments
    ]

    assert len(scene_ids) == len(
        set(scene_ids)
    )


def test_empty_alpha_assignments():

    assert assign_alphas([]) == []


def test_csv_writer(tmp_path):

    path = tmp_path / "sample.csv"

    write_csv(

        path,

        [
            {
                "severity": "Medium",
                "split": "train",
            }
        ],

        ["severity", "split"],
    )

    assert path.is_file()

    content = path.read_text(
        encoding="utf-8"
    )

    assert "Medium,train" in content
