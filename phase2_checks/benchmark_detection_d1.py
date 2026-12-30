"""D1: paired clean/rainy development benchmark, without fake ground truth."""
import argparse
import csv
import gc
import json
import random
import shutil
import statistics
from collections import defaultdict
from datetime import datetime
from pathlib import Path

CLASSES = ("No Rain", "Light", "Medium", "Heavy")
VARIANTS = ("high", "320", "ssdlite")


def select_scenes(rows, count, seed):
    groups = defaultdict(dict)
    for row in rows:
        if row["split"] != "validation":
            continue
        scene, sev = row["scene_group_id"], row["severity"]
        if sev in groups[scene]:
            raise ValueError(f"Duplicate validation label: {scene} {sev}")
        groups[scene][sev] = row
    if not groups or any(set(g) != set(CLASSES) for g in groups.values()):
        raise ValueError("Incomplete validation scene groups")
    if not 1 <= count <= len(groups):
        raise ValueError("Invalid scene count")
    ids = sorted(random.Random(seed).sample(sorted(groups), count))
    return [(scene, groups[scene]) for scene in ids]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--device", choices=["cuda", "cpu"], default="cuda")
    p.add_argument("--scenes", type=int, default=12)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--variants", nargs="+", choices=VARIANTS, default=list(VARIANTS))
    p.add_argument("--prepare-only", action="store_true")
    a = p.parse_args()
    if len(set(a.variants)) != len(a.variants):
        p.error("Each model variant must be unique")

    from PIL import Image
    from vision.severity_phase2.dataset import (
        DEFAULT_MANIFEST, DEFAULT_DATA_ROOT, load_verified_manifest, resolve_image_path)
    records = load_verified_manifest(DEFAULT_MANIFEST)
    plan = select_scenes(records, a.scenes, a.seed)
    out = Path("outputs/detection_d1") / datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    out.mkdir(parents=True, exist_ok=False)
    (out/"clean_references").mkdir()
    items, truth = [], []
    for idx, (scene, group) in enumerate(plan, 1):
        paths = {c: resolve_image_path(DEFAULT_DATA_ROOT, group[c]["image_path"]) for c in CLASSES}
        sizes = {}
        for c, path in paths.items():
            with Image.open(path) as im:
                sizes[c] = im.size
        if len(set(sizes.values())) != 1:
            raise RuntimeError(f"Image geometry differs in {scene}")
        ref_name = f"scene_{idx:03d}.png"
        with Image.open(paths["No Rain"]) as im:
            im.convert("RGB").save(out/"clean_references"/ref_name)
        w, h = sizes["No Rain"]
        truth.append({"scene_group_id": scene, "image": f"clean_references/{ref_name}",
                      "width": w, "height": h, "reviewed": False, "boxes": []})
        for c, path in paths.items():
            items.append({"scene_group_id": scene, "severity": c,
                          "image_path": str(path), "width": w, "height": h})
    with (out/"scenes.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(items[0]))
        writer.writeheader()
        writer.writerows(items)
    (out/"annotations_template.json").write_text(json.dumps({
        "instructions": "Human-review every clean image and confirm alignment with rainy versions. Boxes are native pixel xyxy, using COCO class names. Mark reviewed true only after exhaustive review. Empty reviewed image means no known target objects. Do not treat detector predictions as independent annotations.",
        "box_example": {"class_name": "person", "bbox": [10, 20, 100, 200]},
        "scenes": truth}, indent=2), encoding="utf-8")
    print("Output:", out, flush=True)
    print("Selected scenes:", a.scenes, "| native-resolution inputs:", len(items), flush=True)
    if a.prepare_only:
        print("Status: prepared; no detection run")
        return

    import torch
    from vision.detection.faster_rcnn_adapter import FasterRCNNDetector
    from vision.detection.ssdlite_adapter import SSDLiteDetector
    if a.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable")

    summary = []
    # Load just one detector at a time to protect 2GB GPU memory.
    with (out/"predictions.jsonl").open("w", encoding="utf-8") as stream:
        for variant in a.variants:
            detector = (SSDLiteDetector(device=a.device) if variant == "ssdlite"
                        else FasterRCNNDetector(device=a.device, variant=variant))
            try:
                detector.warmup(iterations=2)
                per_severity = defaultdict(list)
                for i, item in enumerate(items, 1):
                    # Retain low-confidence candidates for later threshold sweep.
                    result, annotated = detector.detect(item["image_path"], threshold=.05)
                    del annotated
                    if result["image_size"] != [item["width"], item["height"]]:
                        raise RuntimeError("Detector image size mismatch")
                    record = {"variant": variant, **item, "result": result}
                    stream.write(json.dumps(record, allow_nan=False)+"\n")
                    stream.flush()
                    per_severity[item["severity"]].append(result)
                    print(f"{variant:7} {i:03}/{len(items)} | {item['scene_group_id']} | {item['severity']} | {result['inference_ms']} ms", flush=True)
                for c in CLASSES:
                    results = per_severity[c]
                    peaks = [r["peak_gpu_allocated_mib"] for r in results if r["peak_gpu_allocated_mib"] is not None]
                    summary.append({
                        "variant": variant, "severity": c, "images": len(results),
                        "mean_inference_ms": statistics.mean(r["inference_ms"] for r in results),
                        "peak_gpu_allocated_mib": max(peaks) if peaks else None,
                        "mean_count_at_0.5": statistics.mean(sum(d["confidence"] >= .5 for d in r["detections"]) for r in results),
                    })
            finally:
                del detector
                gc.collect()
                if a.device == "cuda":
                    torch.cuda.empty_cache()
    (out/"summary.json").write_text(json.dumps({
        "status": "completed", "scenes": a.scenes, "input_images": len(items),
        "variants": a.variants, "seed": a.seed, "results": summary,
        "ground_truth_available": False, "independent_test_validated": False,
        "limitations": ["Counts are descriptive only; no detection accuracy or mAP claimed.",
                        "Threshold .05 retains candidates after model-internal NMS and score filtering.",
                        "Clean-reference annotations must be human-reviewed before scoring.",
                        "Restoration comparison follows in D2."],
        }, indent=2, allow_nan=False), encoding="utf-8")
    print("Status: completed | Output:", out)


if __name__ == "__main__":
    main()
