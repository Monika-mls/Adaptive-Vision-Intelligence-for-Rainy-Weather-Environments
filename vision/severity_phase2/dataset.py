"""Four-class severity dataset for Phase II."""

import csv
import hashlib
import json

from collections import Counter
from pathlib import Path

import torch
from torch.utils.data import Dataset, DataLoader

from vision.severity.predict import preprocess_image

from vision.severity_phase2.finalize_dataset import (
    validate_manifest,
)


CLASS_NAMES = (
    "No Rain",
    "Light",
    "Medium",
    "Heavy",
)

CLASS_TO_INDEX = {
    name: index
    for index, name in enumerate(CLASS_NAMES)
}

NUM_CLASSES = len(CLASS_NAMES)

DEFAULT_MANIFEST = Path(
    "datasets/severity_phase2/finalized/"
    "20261129_150405_836145/severity_phase2.csv"
)

DEFAULT_DATA_ROOT = Path("datasets")


def load_verified_manifest(manifest_path):

    manifest_path = Path(manifest_path)

    if not manifest_path.is_file():
        raise FileNotFoundError(manifest_path)

    audit_path = (
        manifest_path.parent / "final_audit.json"
    )

    audit = json.loads(
        audit_path.read_text(encoding="utf-8")
    )

    if audit.get("status") != "experimental_training_ready":

        raise RuntimeError(
            "Dataset has not passed finalization."
        )

    actual_hash = hashlib.sha256(
        manifest_path.read_bytes()
    ).hexdigest()

    if actual_hash != audit["final_manifest_sha256"]:

        raise RuntimeError(
            "Manifest changed after finalization."
        )

    if audit["class_to_index"] != CLASS_TO_INDEX:

        raise ValueError(
            "Dataset class mapping mismatch."
        )

    with manifest_path.open(
        newline="",
        encoding="utf-8-sig",
    ) as file:

        records = list(csv.DictReader(file))

    if len(records) != audit["retained_records"]:

        raise RuntimeError(
            "Manifest record count mismatch."
        )

    validate_manifest(records)

    return records


def resolve_image_path(data_root, relative_path):

    data_root = Path(data_root).resolve()

    relative = Path(relative_path)

    if relative.is_absolute() or ".." in relative.parts:

        raise ValueError(
            f"Unsafe image path: {relative_path}"
        )

    path = (data_root / relative).resolve()

    if not path.is_relative_to(data_root):

        raise ValueError(
            f"Image path outside dataset: {path}"
        )

    if not path.is_file():
        raise FileNotFoundError(path)

    return path


class FourClassSeverityDataset(Dataset):

    def __init__(
        self,
        manifest_path=DEFAULT_MANIFEST,
        data_root=DEFAULT_DATA_ROOT,
        split="train",
    ):

        if split not in ("train", "validation"):

            raise ValueError(
                f"Unsupported split: {split}"
            )

        self.split = split

        self.manifest_path = Path(manifest_path)

        self.data_root = Path(data_root)

        records = load_verified_manifest(
            self.manifest_path
        )

        self.samples = []

        for row in records:

            if row["split"] != split:
                continue

            severity = row["severity"]

            if severity not in CLASS_TO_INDEX:

                raise ValueError(
                    f"Unknown class: {severity}"
                )

            label = CLASS_TO_INDEX[severity]

            if int(row["label_index"]) != label:

                raise ValueError(
                    "Incorrect class label index."
                )

            path = resolve_image_path(
                self.data_root,
                row["image_path"],
            )

            self.samples.append({

                "path": path,

                "label": label,

                "severity": severity,

                "scene_group_id":
                    row["scene_group_id"],

                "label_source":
                    row["label_source"],

                "dataset": row["dataset"],
            })

        if not self.samples:

            raise ValueError(
                f"Empty dataset split: {split}"
            )

        self.class_counts = dict(
            Counter(
                sample["severity"]
                for sample in self.samples
            )
        )

        if set(self.class_counts) != set(CLASS_NAMES):

            raise ValueError(
                f"Missing classes in {split}."
            )

        print(
            f"[{split}] Loaded "
            f"{len(self.samples)} images."
        )

        print("Class counts:", self.class_counts)

    def __len__(self):

        return len(self.samples)

    def __getitem__(self, index):

        sample = self.samples[index]

        batch, _ = preprocess_image(
            sample["path"]
        )

        tensor = batch.squeeze(0)

        if tensor.shape != (3, 224, 224):

            raise RuntimeError(
                f"Unexpected tensor: {tensor.shape}"
            )

        if not torch.isfinite(tensor).all():

            raise RuntimeError(
                "Non-finite image tensor."
            )

        label = torch.tensor(
            sample["label"],
            dtype=torch.long,
        )

        return tensor, label


def create_four_class_dataloader(
    manifest_path=DEFAULT_MANIFEST,
    data_root=DEFAULT_DATA_ROOT,
    split="train",
    batch_size=4,
    shuffle=None,
    seed=42,
):

    if batch_size < 1:

        raise ValueError(
            "Batch size must be positive."
        )

    dataset = FourClassSeverityDataset(
        manifest_path=manifest_path,
        data_root=data_root,
        split=split,
    )

    if shuffle is None:
        shuffle = split == "train"

    generator = torch.Generator()

    generator.manual_seed(seed)

    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=0,
        pin_memory=False,
        generator=generator,
    )