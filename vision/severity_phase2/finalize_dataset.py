
"""
Finalize the experimental four-class dataset.

Preserves:
- Original images
- Original candidate manifest
- Original dataset splits
- Synthetic Medium label provenance

Excludes complete flagged scene groups.
"""

import argparse
import csv
import json
import hashlib

from pathlib import Path
from datetime import datetime
from collections import Counter

from vision.severity_phase2.prepare_realrain import (
    DATASET_ROOT,
    FIELDNAMES,
    CLASS_TO_INDEX,
    audit_records,
    resolve_dataset_path,
    inspect_image,
)


CLASSES = set(CLASS_TO_INDEX)

SPLITS = {"train", "validation"}


def parse_args():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--manifest",
        required=True,
    )

    parser.add_argument(
        "--exclusions",
        required=True,
    )

    parser.add_argument(
        "--review-completed",
        action="store_true",
        help="Confirm manual review is completed",
    )

    return parser.parse_args()


def read_csv(path):

    with path.open(
        "r",
        encoding="utf-8-sig",
        newline="",
    ) as file:

        return list(csv.DictReader(file))


def filter_records(records, excluded_groups):

    retained = []

    excluded = []

    for record in records:

        group = record["scene_group_id"]

        if group in excluded_groups:

            excluded.append({
                **record,
                "exclusion_reason":
                    excluded_groups[group],
            })

        else:

            retained.append(dict(record))

    return retained, excluded


def validate_manifest(records):

    if not records:
        raise ValueError("Empty dataset.")

    counts = Counter()

    for record in records:

        split = record["split"]
        severity = record["severity"]

        if split not in SPLITS:
            raise ValueError(
                f"Unexpected split: {split}"
            )

        if severity not in CLASSES:
            raise ValueError(
                f"Invalid class: {severity}"
            )

        if int(record["label_index"]) != (
            CLASS_TO_INDEX[severity]
        ):

            raise ValueError(
                f"Incorrect class index: {severity}"
            )

        if severity == "Medium":

            if "Synthetic" not in record[
                "label_source"
            ]:

                raise ValueError(
                    "Missing synthetic Medium provenance."
                )

        counts[(split, severity)] += 1

    for split in SPLITS:

        for severity in CLASSES:

            if counts[(split, severity)] == 0:

                raise ValueError(
                    f"Missing class: {split}/{severity}"
                )

    audit = audit_records(records)

    for key in (

        "cross_split_scene_groups",
        "cross_split_duplicate_images",
        "conflicting_image_labels",
        "duplicate_images",
    ):

        if audit[key]:

            raise RuntimeError(
                f"Dataset audit failed: {key}"
            )

    return audit


def verify_files(records):

    print("\nVerifying dataset image contents...")

    for index, record in enumerate(
        records,
        start=1,
    ):

        path = resolve_dataset_path(
            record["image_path"]
        )

        info = inspect_image(path)

        if info["pixel_sha256"] != record[
            "pixel_sha256"
        ]:

            raise RuntimeError(
                f"Pixel hash changed: {path}"
            )

        if (
            info["width"] != int(record["width"])
            or
            info["height"] != int(record["height"])
        ):

            raise RuntimeError(
                f"Image dimensions changed: {path}"
            )

        if (
            index % 250 == 0
            or index == len(records)
        ):

            print(
                f"Verified {index}/{len(records)}"
            )


def main():

    args = parse_args()

    if not args.review_completed:

        raise RuntimeError(
            "Complete the visual review first."
        )

    manifest_path = Path(
        args.manifest
    ).resolve()

    exclusions_path = Path(
        args.exclusions
    ).resolve()

    records = read_csv(manifest_path)

    generation_report = json.loads(
        (
            manifest_path.parent
            / "generation_report.json"
        ).read_text(encoding="utf-8")
    )

    if (
        generation_report["status"]
        != "candidate_prepared"

        or generation_report["smoke_test"]

        or generation_report["errors"]
    ):

        raise RuntimeError(
            "Not a successful full generation run."
        )

    if len(records) != generation_report[
        "combined_records"
    ]:

        raise RuntimeError(
            "Candidate manifest count mismatch."
        )

    exclusion_rows = read_csv(
        exclusions_path
    )

    excluded_groups = {}

    for row in exclusion_rows:

        group = row["scene_group_id"].strip()

        reason = row["reason"].strip()

        if not group or not reason:

            raise ValueError(
                "Every exclusion needs an ID and reason."
            )

        excluded_groups[group] = reason

    available_groups = {

        record["scene_group_id"]

        for record in records
    }

    unknown = set(excluded_groups) - available_groups

    if unknown:

        raise ValueError(
            f"Unknown exclusion groups: {unknown}"
        )

    retained, removed = filter_records(
        records,
        excluded_groups,
    )

    audit = validate_manifest(retained)

    verify_files(retained)

    run_id = datetime.now().strftime(
        "%Y%m%d_%H%M%S_%f"
    )

    output = (

        DATASET_ROOT

        / "severity_phase2"

        / "finalized"

        / run_id
    )

    output.mkdir(
        parents=True,
        exist_ok=False,
    )

    final_manifest = (
        output / "severity_phase2.csv"
    )

    with final_manifest.open(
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

    report = {

        "status": "experimental_training_ready",

        "source_manifest": str(manifest_path),

        "source_manifest_sha256": hashlib.sha256(
            manifest_path.read_bytes()
        ).hexdigest(),

        "final_manifest_sha256": hashlib.sha256(
            final_manifest.read_bytes()
        ).hexdigest(),

        "original_records": len(records),

        "retained_records": len(retained),

        "excluded_records": len(removed),

        "excluded_scene_groups": excluded_groups,

        "removed_image_records": removed,

        "class_to_index": CLASS_TO_INDEX,

        "audit": audit,

        "limitations": [
            "Medium Rain is synthetic.",
            "Natural Medium Rain validation is pending.",
            "Exact hashing does not detect all near duplicates.",
            "Manual visual inspection does not establish licensing.",
            "Experimental use only, subject to dataset permissions.",
        ],
    }

    report_path = output / "final_audit.json"

    report_path.write_text(

        json.dumps(report, indent=2),

        encoding="utf-8",
    )

    print("\nFINAL DATASET COUNTS")

    for key, count in audit["counts"].items():

        print(f"{key}: {count}")

    print("\nOriginal records:", len(records))
    print("Retained records:", len(retained))
    print("Excluded records:", len(removed))

    print("\nManifest:", final_manifest)
    print("Audit:", report_path)

    print("\n[PASS] Experimental manifest prepared.")

    print("No original data was deleted.")
    print("No training was performed.")


if __name__ == "__main__":
    main()
