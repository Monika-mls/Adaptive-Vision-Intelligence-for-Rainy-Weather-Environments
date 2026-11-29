
"""Unit tests for Phase II dataset deduplication."""

import pytest

from vision.severity_phase2.deduplicate_realrain import (
    UnionFind,
    link_related_scenes,
    find_validation_exclusions,
    deduplicate_records,
)

from vision.severity_phase2.prepare_realrain import (
    audit_records,
)


def make_record(
    scene,
    split,
    severity,
    image_hash,
):

    return {
        "scene_group_id": scene,

        "split": split,

        "severity": severity,

        "pixel_sha256": image_hash,

        "image_path": (
            f"{split}/{scene}/{severity}.png"
        ),
    }


def test_union_find():

    groups = UnionFind()

    groups.union("A", "B")

    assert (
        groups.find("A")
        == groups.find("B")
    )


def test_transitive_scene_grouping():

    groups = UnionFind()

    groups.union("A", "B")

    groups.union("B", "C")

    assert (
        groups.find("A")
        == groups.find("C")
    )


def test_independent_scenes():

    groups = UnionFind()

    assert (
        groups.find("A")
        != groups.find("B")
    )


def test_link_duplicate_scenes():

    records = [

        make_record(
            "A", "train", "No Rain", "hash1"
        ),

        make_record(
            "B", "train", "No Rain", "hash1"
        ),
    ]

    mapping = link_related_scenes(records)

    assert mapping["A"] == mapping["B"]


def test_validation_scene_exclusion():

    records = [

        make_record(
            "526", "train", "Light", "hash1"
        ),

        make_record(
            "608",
            "validation",
            "Light",
            "hash1",
        ),

        make_record(
            "608",
            "validation",
            "Heavy",
            "different_hash",
        ),
    ]

    mapping = link_related_scenes(records)

    excluded = find_validation_exclusions(
        records,
        mapping,
    )

    assert excluded == {"608"}


def test_cross_split_scene_removed():

    records = [

        make_record(
            "526", "train", "Light", "hash1"
        ),

        make_record(
            "608",
            "validation",
            "Light",
            "hash1",
        ),

        make_record(
            "608",
            "validation",
            "Heavy",
            "hash2",
        ),
    ]

    retained, removed, excluded, _ = (
        deduplicate_records(records)
    )

    assert len(retained) == 1

    assert len(removed) == 2

    assert excluded == ["608"]

    assert all(

        record["split"] == "train"

        for record in retained
    )


def test_duplicate_training_image_removed():

    records = [

        make_record(
            "A", "train", "Light", "hash1"
        ),

        make_record(
            "B", "train", "Light", "hash1"
        ),
    ]

    retained, removed, excluded, _ = (
        deduplicate_records(records)
    )

    assert len(retained) == 1

    assert len(removed) == 1

    assert excluded == []

    assert removed[0]["removal_reason"] == (
        "duplicate_image_content"
    )


def test_distinct_rain_variants_preserved():

    records = [

        make_record(
            "A", "train", "No Rain", "clean"
        ),

        make_record(
            "B", "train", "No Rain", "clean"
        ),

        make_record(
            "A", "train", "Light", "rain1"
        ),

        make_record(
            "B", "train", "Light", "rain2"
        ),
    ]

    retained, removed, _, _ = (
        deduplicate_records(records)
    )

    assert len(retained) == 3

    assert len(removed) == 1

    rainy = [

        record

        for record in retained

        if record["severity"] == "Light"
    ]

    assert len(rainy) == 2

    assert (
        rainy[0]["scene_group_id"]
        == rainy[1]["scene_group_id"]
    )


def test_conflicting_labels_rejected():

    records = [

        make_record(
            "A", "train", "Light", "hash1"
        ),

        make_record(
            "B", "train", "Heavy", "hash1"
        ),
    ]

    with pytest.raises(ValueError):

        deduplicate_records(records)


def test_original_records_not_modified():

    records = [

        make_record(
            "A", "train", "No Rain", "hash1"
        ),

        make_record(
            "B", "train", "No Rain", "hash1"
        ),
    ]

    original = [

        dict(record)

        for record in records
    ]

    deduplicate_records(records)

    assert records == original


def test_corrected_audit_has_no_duplicates():

    records = [

        make_record(
            "A", "train", "Light", "hash1"
        ),

        make_record(
            "B", "train", "Light", "hash1"
        ),

        make_record(
            "C", "validation", "Heavy", "hash2"
        ),
    ]

    retained, _, _, _ = (
        deduplicate_records(records)
    )

    audit = audit_records(retained)

    assert audit["duplicate_images"] == {}

    assert audit[
        "cross_split_duplicate_images"
    ] == {}

    assert audit[
        "cross_split_scene_groups"
    ] == {}


def test_empty_input():

    retained, removed, excluded, mapping = (
        deduplicate_records([])
    )

    assert retained == []

    assert removed == []

    assert excluded == []

    assert mapping == {}
