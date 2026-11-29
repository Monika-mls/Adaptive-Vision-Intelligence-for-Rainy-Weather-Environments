import pytest
import torch

from phase2_checks.evaluate_paired_severity import (
    expected_severity,
    compare_pair,
    group_scene_predictions,
    summarize_ordering,
)


def make_scene(
    scores,
    scene="scene_1",
):

    return [
        {
            "scene_group_id": scene,
            "actual_severity": name,
            "severity_score": score,
        }

        for name, score in zip(
            ("No Rain", "Light", "Medium", "Heavy"),
            scores,
        )
    ]


def test_exact_severity_scores():

    probabilities = torch.eye(4)

    scores = expected_severity(
        probabilities
    )

    assert torch.equal(
        scores,
        torch.arange(
            4,
            dtype=torch.float32,
        ),
    )


def test_uniform_probabilities():

    probabilities = torch.full(
        (1, 4),
        0.25,
    )

    scores = expected_severity(
        probabilities
    )

    assert scores.item() == pytest.approx(1.5)


def test_weighted_score():

    probabilities = torch.tensor([
        [0.1, 0.2, 0.3, 0.4]
    ])

    scores = expected_severity(
        probabilities
    )

    assert scores.item() == pytest.approx(2.0)


def test_invalid_probability_shape():

    with pytest.raises(ValueError):

        expected_severity(
            torch.ones(2, 3)
        )


def test_invalid_probability_sum():

    with pytest.raises(ValueError):

        expected_severity(
            torch.ones(1, 4)
        )


def test_negative_probability():

    with pytest.raises(ValueError):

        expected_severity(
            torch.tensor([
                [-0.1, 0.1, 0.4, 0.6]
            ])
        )


def test_nonfinite_probability():

    with pytest.raises(ValueError):

        expected_severity(
            torch.tensor([
                [float("nan"), 0, 0, 1]
            ])
        )


def test_correct_pair():

    assert compare_pair(
        1.0, 2.0
    ) == "correct"


def test_reversed_pair():

    assert compare_pair(
        2.0, 1.0
    ) == "reversed"


def test_tied_pair():

    assert compare_pair(
        1.0, 1.0
    ) == "tie"


def test_perfect_ordering():

    rows = make_scene(
        [0.1, 1.0, 2.0, 2.9]
    )

    report, _ = summarize_ordering(rows)

    assert report["total_pairs"] == 6

    assert report["correctly_ordered_pairs"] == 6

    assert report["overall_pairwise_accuracy"] == 1

    assert report["complete_ordering_accuracy"] == 1

    assert report["medium_between_endpoints_rate"] == 1


def test_reversed_ordering():

    rows = make_scene(
        [3.0, 2.0, 1.0, 0.0]
    )

    report, _ = summarize_ordering(rows)

    assert report["total_pairs"] == 6

    assert report["overall_pairwise_accuracy"] == 0

    assert report["complete_ordering_accuracy"] == 0


def test_medium_outside_endpoints():

    rows = make_scene(
        [0.0, 1.0, 2.8, 2.5]
    )

    report, _ = summarize_ordering(rows)

    assert report["medium_between_endpoints_rate"] == 0

    assert report["complete_ordering_accuracy"] == 0

    assert report["correctly_ordered_pairs"] == 5


def test_incomplete_scene():

    rows = make_scene(
        [0.0, 1.0, 2.0]
    )

    report, _ = summarize_ordering(rows)

    assert report["total_pairs"] == 3

    assert report["complete_four_class_groups"] == 0

    assert report["complete_ordering_accuracy"] is None


def test_duplicate_severity_rejected():

    rows = make_scene(
        [0.0, 1.0, 2.0, 3.0]
    )

    rows.append(dict(rows[0]))

    with pytest.raises(ValueError):

        group_scene_predictions(rows)


def test_multiple_scene_groups():

    rows = (
        make_scene(
            [0.0, 1.0, 2.0, 3.0],
            scene="scene_1",
        )

        + make_scene(
            [3.0, 2.0, 1.0, 0.0],
            scene="scene_2",
        )
    )

    report, _ = summarize_ordering(rows)

    assert report["scene_groups"] == 2

    assert report["total_pairs"] == 12

    assert report["overall_pairwise_accuracy"] == 0.5

    assert report["complete_ordering_accuracy"] == 0.5


def test_all_scores_tied():

    rows = make_scene(
        [1.5, 1.5, 1.5, 1.5]
    )

    report, _ = summarize_ordering(rows)

    assert report["overall_pairwise_accuracy"] == 0

    assert all(
        pair["ties"] == 1

        for pair in report["pairs"].values()
    )