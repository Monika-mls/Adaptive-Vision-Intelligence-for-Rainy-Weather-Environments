
"""
Phase II - RealRain-1k dataset deduplication.

Policy:
1. Preserve original dataset files.
2. Preserve original training assignments.
3. Exclude validation scenes duplicated in training.
4. Deduplicate identical images within each split.
5. Link scenes sharing identical image content.
6. Generate a separate audited manifest.
"""

import csv
import json

from collections import Counter, defaultdict
from pathlib import Path

from vision.severity_phase2.prepare_realrain import (
    ROOT,
    FIELDNAMES,
    CLASS_TO_INDEX,
    read_source_manifest,
    prepare_records,
    audit_records,
)


OUTPUT_ROOT = (
    ROOT / "datasets" / "severity_phase2"
)

OUTPUT_MANIFEST = (
    OUTPUT_ROOT / "realrain_deduplicated.csv"
)

OUTPUT_REPORT = (
    OUTPUT_ROOT / "realrain_dedup_audit.json"
)


class UnionFind:
    """Group scenes that share identical images."""

    def __init__(self):

        self.parent = {}

    def find(self, item):

        if item not in self.parent:

            self.parent[item] = item

        if self.parent[item] != item:

            self.parent[item] = self.find(
                self.parent[item]
            )

        return self.parent[item]

    def union(self, first, second):

        root_first = self.find(first)

        root_second = self.find(second)

        if root_first == root_second:
            return

        # Deterministic representative.
        representative = min(
            root_first,
            root_second,
        )

        other = max(
            root_first,
            root_second,
        )

        self.parent[other] = representative


def link_related_scenes(records):

    groups = UnionFind()

    hashes = defaultdict(list)

    for record in records:

        scene = record["scene_group_id"]

        groups.find(scene)

        hashes[
            record["pixel_sha256"]
        ].append(scene)

    for scenes in hashes.values():

        first = scenes[0]

        for scene in scenes[1:]:

            groups.union(first, scene)

    return {
        record["scene_group_id"]:
            groups.find(
                record["scene_group_id"]
            )
        for record in records
    }


def find_validation_exclusions(
    records,
    scene_mapping,
):

    component_splits = defaultdict(set)

    for record in records:

        scene = record["scene_group_id"]

        component = scene_mapping[scene]

        component_splits[component].add(
            record["split"]
        )

    contaminated_components = {

        component

        for component, splits
        in component_splits.items()

        if "train" in splits
        and "validation" in splits
    }

    exclusions = {

        record["scene_group_id"]

        for record in records

        if record["split"] == "validation"

        and scene_mapping[
            record["scene_group_id"]
        ] in contaminated_components
    }

    return exclusions


def deduplicate_records(records):

    original_audit = audit_records(records)

    if original_audit[
        "conflicting_image_labels"
    ]:

        raise ValueError(
            "Identical images have conflicting labels. "
            "Manual investigation is required."
        )

    scene_mapping = link_related_scenes(
        records
    )

    excluded_scenes = (
        find_validation_exclusions(
            records,
            scene_mapping,
        )
    )

    retained = []
    removed = []

    seen_hashes = set()

    sorted_records = sorted(
        records,

        key=lambda record: (
            record["split"] != "train",
            record["severity"],
            record["image_path"],
        ),
    )

    for original_record in sorted_records:

        record = dict(original_record)

        original_scene = record[
            "scene_group_id"
        ]

        # Remove all variants of contaminated
        # validation scenes.

        if (
            record["split"] == "validation"

            and original_scene
            in excluded_scenes
        ):

            removed.append({
                **record,

                "removal_reason":
                    "validation_scene_seen_in_training",
            })

            continue

        image_hash = record[
            "pixel_sha256"
        ]

        # Retain only one copy of each exact image.

        if image_hash in seen_hashes:

            removed.append({
                **record,

                "removal_reason":
                    "duplicate_image_content",
            })

            continue

        seen_hashes.add(image_hash)

        # Link related scenes using a common group.

        record["scene_group_id"] = (
            scene_mapping[original_scene]
        )

        retained.append(record)

    return (
        retained,
        removed,
        sorted(excluded_scenes),
        scene_mapping,
    )


def main():

    print("=" * 70)

    print(
        "PHASE II - REALRAIN DATASET DEDUPLICATION"
    )

    print("=" * 70)

    rows = read_source_manifest()

    (
        records,
        errors,
        skipped_test_rows,
        target_differences,
    ) = prepare_records(rows)

    if errors:

        raise RuntimeError(
            f"Dataset preparation errors: {errors}"
        )

    if target_differences:

        raise RuntimeError(
            "Light and Heavy clean targets differ. "
            "Manual investigation required."
        )

    original_audit = audit_records(
        records
    )

    (
        retained,
        removed,
        excluded_scenes,
        scene_mapping,
    ) = deduplicate_records(records)

    corrected_audit = audit_records(
        retained
    )

    required_classes = {
        "No Rain",
        "Light",
        "Heavy",
    }

    missing_categories = []

    for split in ("train", "validation"):

        available = {

            row["severity"]

            for row in retained

            if row["split"] == split
        }

        for severity in sorted(
            required_classes - available
        ):

            missing_categories.append(
                f"{split}/{severity}"
            )

    blocked = bool(

        not retained

        or missing_categories

        or corrected_audit[
            "cross_split_scene_groups"
        ]

        or corrected_audit[
            "cross_split_duplicate_images"
        ]

        or corrected_audit[
            "conflicting_image_labels"
        ]

        or corrected_audit[
            "duplicate_images"
        ]
    )

    removal_counts = Counter(

        item["removal_reason"]

        for item in removed
    )

    linked_scenes = defaultdict(list)

    for scene, representative in (
        scene_mapping.items()
    ):

        linked_scenes[
            representative
        ].append(scene)

    linked_scene_groups = {

        representative: sorted(scenes)

        for representative, scenes
        in linked_scenes.items()

        if len(scenes) > 1
    }

    report = {

        "dataset": "RealRain-1k",

        "status": (
            "blocked"
            if blocked
            else "candidate_prepared"
        ),

        "original_records": len(records),

        "retained_records": len(retained),

        "removed_records": len(removed),

        "excluded_validation_scenes": (
            excluded_scenes
        ),

        "removal_counts": dict(
            removal_counts
        ),

        "linked_scene_groups": (
            linked_scene_groups
        ),

        "missing_categories": (
            missing_categories
        ),

        "skipped_test_rows": (
            skipped_test_rows
        ),

        "class_to_index": CLASS_TO_INDEX,

        "original_audit": original_audit,

        "corrected_audit": corrected_audit,

        "removed_image_records": removed,

        "limitations": [
            "Only exact pixel duplicates are detected.",
            "Near-duplicate scenes may still exist.",
            "Medium Rain has not been added.",
            "Clean images require visual review.",
            "Original checkpoint validation metrics "
            "require reevaluation.",
        ],
    }

    OUTPUT_ROOT.mkdir(
        parents=True,
        exist_ok=True,
    )

    OUTPUT_REPORT.write_text(

        json.dumps(
            report,
            indent=2,
        ),

        encoding="utf-8",
    )

    print("\nORIGINAL RECORDS:", len(records))

    print("RETAINED RECORDS:", len(retained))

    print("REMOVED RECORDS:", len(removed))

    print(
        "\nExcluded validation scenes:",
        excluded_scenes,
    )

    print("\nRemoval reasons:")

    for reason, count in sorted(
        removal_counts.items()
    ):

        print(f"{reason}: {count}")

    print("\nCORRECTED DATASET COUNTS")

    for name, count in (
        corrected_audit["counts"].items()
    ):

        print(f"{name}: {count}")

    print("\nFINAL AUDIT")

    print(
        "Cross-split scenes:",

        len(
            corrected_audit[
                "cross_split_scene_groups"
            ]
        ),
    )

    print(
        "Cross-split image duplicates:",

        len(
            corrected_audit[
                "cross_split_duplicate_images"
            ]
        ),
    )

    print(
        "Remaining exact duplicates:",

        len(
            corrected_audit[
                "duplicate_images"
            ]
        ),
    )

    print(
        "Conflicting labels:",

        len(
            corrected_audit[
                "conflicting_image_labels"
            ]
        ),
    )

    print("Audit report:", OUTPUT_REPORT)

    if blocked:

        print(
            "\n[BLOCKED] Corrected dataset failed audit."
        )

        print(
            "Do not use a previously generated "
            "manifest for training."
        )

        raise SystemExit(1)

    with OUTPUT_MANIFEST.open(

        "w",

        encoding="utf-8",

        newline="",

    ) as file:

        writer = csv.DictWriter(
            file,
            fieldnames=FIELDNAMES,
        )

        writer.writeheader()

        writer.writerows(retained)

    print("\nManifest:", OUTPUT_MANIFEST)

    print(
        "[PASS] Deduplicated RealRain "
        "candidate manifest prepared."
    )

    print("Original images were not modified.")

    print("Original Phase I manifest was preserved.")

    print("No training was performed.")


if __name__ == "__main__":

    main()
