
"""
Inspect existing image datasets before Phase II expansion.

This script is read-only.

It does not:
- Download datasets
- Modify images
- Delete files
- Change training splits
- Train models
"""

import argparse
import os
from pathlib import Path
from collections import Counter

from PIL import Image


IMAGE_EXTENSIONS = {
    ".png",
    ".jpg",
    ".jpeg",
    ".bmp",
    ".webp",
    ".tif",
    ".tiff",
}

EXCLUDED_DIRECTORIES = {
    ".git",
    ".venv",
    "venv",
    "node_modules",
    "__pycache__",
    "external_models",
    "checkpoints",
    "outputs",
    ".pytest_cache",
}

METADATA_EXTENSIONS = {
    ".csv",
    ".json",
    ".jsonl",
    ".yaml",
    ".yml",
}

METADATA_KEYWORDS = {
    "manifest",
    "dataset",
    "split",
    "metadata",
    "label",
    "annotation",
    "mapping",
}


def print_section(title):

    print("\n" + "=" * 70)
    print(title)
    print("=" * 70)


def scan_project(root):

    folder_counts = Counter()

    metadata_files = []

    samples = {}

    for current, directories, files in os.walk(root):

        directories[:] = [
            name
            for name in directories
            if name not in EXCLUDED_DIRECTORIES
        ]

        current_path = Path(current)

        relative = current_path.relative_to(root)

        for filename in files:

            path = current_path / filename

            suffix = path.suffix.lower()

            if suffix in IMAGE_EXTENSIONS:

                folder_counts[str(relative)] += 1

                samples.setdefault(
                    str(relative),
                    path,
                )

            if suffix in METADATA_EXTENSIONS:

                lower_name = filename.lower()

                if any(
                    word in lower_name
                    for word in METADATA_KEYWORDS
                ):

                    metadata_files.append(path)

    return folder_counts, metadata_files, samples


def inspect_sample(path):

    try:

        with Image.open(path) as image:

            return {
                "width": image.width,
                "height": image.height,
                "mode": image.mode,
                "readable": True,
            }

    except Exception as error:

        return {
            "readable": False,
            "error": str(error),
        }


def main():

    parser = argparse.ArgumentParser(
        description="Inspect existing datasets"
    )

    parser.add_argument(
        "--root",
        default=".",
    )

    args = parser.parse_args()

    root = Path(args.root).resolve()

    if not root.is_dir():

        raise NotADirectoryError(root)

    print_section(
        "PHASE II - DATASET INSPECTION"
    )

    print("Inspection root:", root)

    counts, metadata, samples = scan_project(root)

    print_section("1. IMAGE DIRECTORIES")

    if not counts:

        print("No image directories found.")

    for folder, count in sorted(counts.items()):

        print(f"{folder} | Images: {count}")

    print_section("2. IMAGE SAMPLES")

    for folder, path in sorted(samples.items()):

        result = inspect_sample(path)

        print("\nDirectory:", folder)
        print("Sample:", path.name)

        if result["readable"]:

            print(
                "Dimensions:",
                result["width"],
                "x",
                result["height"],
            )

            print("Mode:", result["mode"])

        else:

            print(
                "Unreadable:",
                result["error"],
            )

    print_section("3. DATASET METADATA FILES")

    if not metadata:

        print("No matching metadata files found.")

    for path in sorted(metadata):

        size_kib = path.stat().st_size / 1024

        print(
            f"{path.relative_to(root)}"
            f" | {size_kib:.2f} KiB"
        )

    print_section("4. DATASET SUMMARY")

    print(
        "Image-containing directories:",
        len(counts),
    )

    print(
        "Total image files:",
        sum(counts.values()),
    )

    print(
        "Dataset metadata files:",
        len(metadata),
    )

    print_section("INSPECTION COMPLETE")

    print("No files were modified.")
    print("No datasets were downloaded.")
    print("No model training was performed.")


if __name__ == "__main__":

    main()
