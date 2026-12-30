"""E12: read-only training severity audit and original test inventory; no training or model inference."""
import argparse
import csv
import hashlib
import json
import random
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path

CLASSES = ("No Rain", "Light", "Medium", "Heavy")
MANIFEST_SHA = "bf281ac4eca184dc12a0ab4dc7c3ec2c66b95ed3eb73adfae1f8fb70e48f2e97"
ORIGINAL_SHA = "c17be05e73f20b08bc5c2921cd7305b14b40ff669be1ffbd78d461214a44e69f"
DEFAULT_MANIFEST = Path("datasets/severity_phase2/finalized/20261129_150405_836145/severity_phase2.csv")


def read_csv(path):
    with Path(path).open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def file_sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def relative_path(root, value):
    p = Path(value)
    if not value or p.is_absolute() or ".." in p.parts or p.drive:
        raise ValueError(f"Unsafe or empty dataset path: {value}")
    return root / p


def group_manifest(rows):
    splits = {"train": defaultdict(list), "validation": defaultdict(list)}
    for r in rows:
        if r["severity"] != CLASSES[int(r["label_index"])]:
            raise ValueError("Invalid label index")
        splits[r["split"]][r["scene_group_id"]].append(r)
    if set(splits["train"]) & set(splits["validation"]):
        raise ValueError("Training/validation scene overlap")
    return splits


def eligible_training_groups(groups):
    eligible = {}
    excluded = []
    for group, rows in sorted(groups.items()):
        if any(r["split"] != "train" for r in rows):
            raise ValueError("Only training rows allowed in paired content audit")
        if sorted(int(r["label_index"]) for r in rows) != list(range(4)):
            excluded.append({"scene_group_id": group, "reason": "incomplete_or_duplicate_label",
                             "class_counts": dict(Counter(r["severity"] for r in rows))})
            continue
        by = {r["severity"]: r for r in rows}
        clean = by["No Rain"]["image_path"]
        if (not clean or any(by[c]["clean_path"] != clean for c in ("No Rain", "Medium", "Heavy"))
                or by["Light"]["image_id"] != by["Heavy"]["image_id"]
                or len({(r["width"], r["height"]) for r in rows}) != 1):
            excluded.append({"scene_group_id": group, "reason": "ambiguous_reference_or_geometry"})
            continue
        eligible[group] = by
    return eligible, excluded


def residual_metrics(rain, clean):
    import numpy as np
    if rain.shape != clean.shape or rain.ndim != 3 or rain.shape[2] != 3:
        raise ValueError("Reference geometry mismatch")
    # float32 subtraction avoids uint8 wraparound. Full-image proxy, not rainfall ground truth.
    diff = np.abs(rain.astype(np.float32) - clean.astype(np.float32))
    h, w = diff.shape[:2]
    side = min(h, w, 224)
    patches = []
    for cy in (.25, .75):
        for cx in (.25, .75):
            x = max(0, min(w-side, round(cx*w-side/2)))
            y = max(0, min(h-side, round(cy*h-side/2)))
            patches.append(float(diff[y:y+side, x:x+side].mean()))
    return {"mae_rgb_8bit": float(diff.mean()), "patch_mae_rgb_8bit": sum(patches)/4,
            "changed_pixel_fraction_gt8": float((diff.max(axis=2) > 8).mean())}


def read_rgb(root, row):
    import numpy as np
    from PIL import Image
    with Image.open(relative_path(root, row["image_path"])) as im:
        if im.size != (int(row["width"]), int(row["height"])):
            raise ValueError(f"Unexpected source geometry: {row['image_path']}")
        return np.array(im.convert("RGB"), dtype=np.uint8)


def audit_training(root, groups):
    records = []
    for i, (group, by) in enumerate(sorted(groups.items()), 1):
        clean = read_rgb(root, by["No Rain"])
        for label in CLASSES[1:]:
            im = read_rgb(root, by[label])
            records.append({"scene_group_id": group, "severity": label,
                            **residual_metrics(im, clean)})
        if i % 50 == 0 or i == len(groups):
            print(f"Training pixel audit: {i}/{len(groups)} scenes", flush=True)
    return records


def summarize(records):
    import numpy as np
    by = defaultdict(dict)
    for r in records:
        by[r["scene_group_id"]][r["severity"]] = r
    fields = ("mae_rgb_8bit", "patch_mae_rgb_8bit", "changed_pixel_fraction_gt8")
    report = {}
    for k in fields:
        per_class = {}
        for c in CLASSES[1:]:
            a = [r[k] for r in records if r["severity"] == c]
            per_class[c] = dict(zip(("p10", "p25", "median", "p75", "p90"),
                                     map(float, np.percentile(a, [10,25,50,75,90]))))
        report[k] = {"quantiles_by_class": per_class,
            "light_less_medium": sum(x["Light"][k] < x["Medium"][k] for x in by.values()),
            "medium_less_heavy": sum(x["Medium"][k] < x["Heavy"][k] for x in by.values()),
            "strict_all_ordered": sum(x["Light"][k] < x["Medium"][k] < x["Heavy"][k] for x in by.values()),
            "scene_count": len(by)}
    return report


def select_review(records, seed=42, random_n=12, ambiguous_n=12):
    by = defaultdict(dict)
    for r in records:
        by[r["scene_group_id"]][r["severity"]] = r["mae_rgb_8bit"]
    def gap(g):
        d = by[g]
        # Nonpositive gaps denote ties/inversions. Ranking is only an audit heuristic.
        return min(d["Medium"]-d["Light"], d["Heavy"]-d["Medium"]) / max(d["Heavy"], 1e-6)
    rng = random.Random(seed)
    chosen = rng.sample(sorted(by), min(random_n, len(by)))
    rest = [g for g in sorted(by, key=lambda g: (gap(g),g)) if g not in chosen][:ambiguous_n]
    return [(g,"random") for g in chosen] + [(g,"small_or_inverted_proxy_gap") for g in rest]


def write_csv(path, rows, fields):
    with path.open("x", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def make_review(root, out, selected, groups):
    from PIL import Image, ImageDraw
    dest = out / "review_sheets"
    dest.mkdir()
    rng = random.Random(43)
    answers, forms = [], []
    for i,(group,kind) in enumerate(selected, 1):
        review_id = f"S{i:03d}"
        labels = list(CLASSES)
        rng.shuffle(labels)
        sheet = Image.new("RGB", (1260, 850), "white")
        draw = ImageDraw.Draw(sheet)
        draw.text((16,12), f"{review_id} - rank the four images by visible rain", fill="black")
        for k,label in enumerate(labels):
            letter = "ABCD"[k]
            row = groups[group][label]
            x,y= 12 + (k%2)*630, 42 + (k//2)*400
            with Image.open(relative_path(root, row["image_path"])) as source:
                image=source.convert("RGB")
                image.thumbnail((605, 365), Image.Resampling.LANCZOS)
                sheet.paste(image,(x+(605-image.width)//2,y+22+(365-image.height)//2))
            draw.text((x,y),letter,fill="black")
            answers.append({"review_id":review_id,"panel":letter,"actual_label":label,
                            "scene_group_id":group,"selection":kind})
        sheet.save(dest/f"{review_id}.jpg", quality=92)
        forms.append({"review_id":review_id,"least_rain":"","second":"","third":"","most_rain":"",
                      "ambiguous_or_tied":"","notes":""})
    write_csv(out/"review_form.csv",forms,list(forms[0]))
    write_csv(out/"review_key_DO_NOT_OPEN_BEFORE_REVIEW.csv",answers,list(answers[0]))


def inventory_original(root, original, development_groups):
    """Metadata and file presence only; do not inspect test pixels or run a model."""
    rows = read_csv(original)
    test = [r for r in rows if r["split"]=="test"]
    groups = defaultdict(list)
    for r in test:
        groups["RealRain-1k:"+r["scene_group_id"]].append(r)
    overlap = sorted(set(groups) & set(development_groups))
    missing = []
    pairs = 0
    for g,rs in groups.items():
        if sorted(r["severity"] for r in rs)==["Heavy","Light"]:
            pairs += 1
        for r in rs:
            for field in ("rainy_path","clean_path"):
                if r.get(field) and not relative_path(root,r[field]).is_file():
                    missing.append(r[field])
    return {"original_test_rows":len(test),"original_test_scene_ids":len(groups),
            "complete_light_heavy_metadata_pairs":pairs,
            "scene_id_overlap_with_finalized_dev":overlap,
            "missing_listed_test_paths":sorted(set(missing)),
            "test_pixels_inspected":False,"test_model_run":False,
            "prior_experiment_provenance_verified":False,
            "pixel_and_near_duplicate_overlap_verified":False,
            "independent_test_validated":False}


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--manifest",type=Path,default=DEFAULT_MANIFEST)
    p.add_argument("--datasets",type=Path,default=Path("datasets"))
    p.add_argument("--original-labels",type=Path)
    p.add_argument("--output-root",type=Path,default=Path("outputs/severity_phase2/e12_data_audit"))
    a=p.parse_args()
    if file_sha(a.manifest)!=MANIFEST_SHA:
        raise RuntimeError("Finalized manifest hash does not match E9/E11")
    groups=group_manifest(read_csv(a.manifest))
    if (len(groups["train"]),len(groups["validation"]))!=(774,110):
        raise RuntimeError("Unexpected scene group counts")
    eligible, excluded=eligible_training_groups(groups["train"])
    if len(eligible)!=755:
        raise RuntimeError("Unexpected number of unambiguous training groups")
    original=a.original_labels
    if original is None:
        matches=[x for x in a.datasets.rglob("severity_labels.csv") if file_sha(x)==ORIGINAL_SHA]
        original=matches[0] if matches else None
    elif file_sha(original)!=ORIGINAL_SHA:
        raise RuntimeError("Original labels hash differs from earlier exported source")
    test_inventory=inventory_original(a.datasets, original, set(groups["train"])|set(groups["validation"])) if original else {
        "status":"original labels not located; rerun with --original-labels",
        "independent_test_validated":False}
    out=a.output_root/datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    out.mkdir(parents=True,exist_ok=False)
    print("Output:",out,flush=True)
    records=audit_training(a.datasets,eligible)
    write_csv(out/"training_residuals.csv",records,list(records[0]))
    selected=select_review(records)
    make_review(a.datasets,out,selected,eligible)
    report={"status":"completed","experiment":"E12_data_audit","manifest_sha256":MANIFEST_SHA,
            "eligible_training_groups":len(eligible),"excluded_from_pairwise_audit":excluded,
            "training_residual_proxy":summarize(records),"review_scene_count":len(selected),
            "original_test_inventory":test_inventory,"training_performed":False,
            "validation_pixels_used":False,"dataset_modified":False,"deployment_changed":False,
            "independent_test_validated":False,
            "interpretation":"Residual metrics are image-difference proxies, not independent physical rain intensity labels."}
    with (out/"summary.json").open("x",encoding="utf-8") as f:
        json.dump(report,f,indent=2,allow_nan=False)
    print(json.dumps(report["training_residual_proxy"],indent=2))
    print("Status: completed")


if __name__=="__main__":
    main()
