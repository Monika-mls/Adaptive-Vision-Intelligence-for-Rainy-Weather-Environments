"""DAWN v3 rain-only detection development benchmark (additive, no training)."""
import argparse
import gc
import hashlib
import io
import json
import random
import statistics
import xml.etree.ElementTree as ET
from collections import Counter
from datetime import datetime
from pathlib import Path
from zipfile import ZipFile

from PIL import Image, ImageOps
from phase2_checks.bdd_detection_d2 import (
    VARIANTS, THRESHOLDS, ap101, ranked_matches, prf, clip_box,
)

CLASSES = ("bus", "car", "motorcycle", "person", "truck")


def digest(data):
    return hashlib.sha256(data).hexdigest()


def file_digest(path):
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def parse_xml(data, filename, width, height):
    root = ET.fromstring(data)
    # One original XML omits the filename extension; match its stem as well.
    if root.tag != "annotation" or root.findtext("filename") not in (filename, Path(filename).stem):
        raise ValueError(f"Annotation filename mismatch: {filename}")
    if (int(root.findtext("size/width")), int(root.findtext("size/height"))) != (width, height):
        raise ValueError(f"Annotation size mismatch: {filename}")
    boxes = []
    for obj in root.findall("object"):
        label = obj.findtext("name", "").strip().lower()
        if label not in CLASSES:
            raise ValueError(f"Unexpected DAWN rain class: {label} in {filename}")
        coords = [float(obj.findtext("bndbox/" + key)) for key in ("xmin", "ymin", "xmax", "ymax")]
        box = clip_box(coords, width, height)
        if box != coords:
            raise ValueError(f"Out-of-bounds source annotation: {filename}")
        boxes.append({"class_name": label, "bbox": box,
                      "ignore": obj.findtext("difficult", "0").strip() == "1"})
    return boxes


def image_hash(data):
    with Image.open(io.BytesIO(data)) as im:
        width, height = im.size
        thumb = ImageOps.grayscale(im).resize((9, 8), Image.Resampling.LANCZOS)
        pixels = list(thumb.get_flattened_data() if hasattr(thumb, "get_flattened_data") else thumb.getdata())
    bits = sum(int(pixels[y*9+x] > pixels[y*9+x+1]) << (y*8+x)
               for y in range(8) for x in range(8))
    return width, height, bits


def group_duplicates(items, threshold=4):
    """Connected groups from SHA256 or conservative 64-bit dHash similarity."""
    parents = list(range(len(items)))
    def find(i):
        while parents[i] != i:
            parents[i] = parents[parents[i]]
            i = parents[i]
        return i
    for i, item in enumerate(items):
        for j, previous in enumerate(items[:i]):
            if (item["image_sha256"] == previous["image_sha256"] or
                (item["dhash"] ^ previous["dhash"]).bit_count() <= threshold):
                parents[find(i)] = find(j)
    groups = {}
    for i, item in enumerate(items):
        groups.setdefault(find(i), []).append(item)
    return [sorted(group, key=lambda x: x["name"]) for group in groups.values()]


def counts(items):
    return dict(sorted(Counter(b["class_name"] for x in items for b in x["boxes"] if not b["ignore"]).items()))


def read_archive(archive, root):
    """Use the original outer Mendeley ZIP; never extract arbitrary archive paths."""
    root.mkdir(parents=True, exist_ok=True)
    with ZipFile(archive) as outer, ZipFile(io.BytesIO(outer.read("DAWN/Rain.zip"))) as inner:
        imgs = {}; xmls = {}
        for member in inner.namelist():
            p = Path(member)
            if p.suffix.lower() not in (".jpg", ".xml"):
                continue
            if p.stem in ("", ".", "..") or not p.stem.startswith("rain_storm-") or not p.stem.split("-")[-1].isdigit():
                raise ValueError(f"Unexpected member: {member}")
            target = imgs if p.suffix.lower() == ".jpg" else xmls
            if p.stem in target:
                raise ValueError(f"Duplicate member stem: {p.stem}")
            target[p.stem] = member
        if set(imgs) != set(xmls) or len(imgs) != 200:
            raise ValueError(f"Expected 200 matching DAWN v3 rain images and XMLs, got {len(imgs)}/{len(xmls)}")
        items = []
        for stem in sorted(imgs):
            filename = stem + ".jpg"
            image_data = inner.read(imgs[stem]); xml_data = inner.read(xmls[stem])
            w, h, dhash = image_hash(image_data)
            boxes = parse_xml(xml_data, filename, w, h)
            # Avoid silent replacement of a different existing image.
            dest = root / filename
            if dest.exists() and file_digest(dest) != digest(image_data):
                raise RuntimeError(f"Different image already exists: {dest}")
            if not dest.exists():
                dest.write_bytes(image_data)
            items.append({"name": filename, "width": w, "height": h,
                          "image_sha256": digest(image_data), "annotation_sha256": digest(xml_data),
                          "dhash": dhash, "boxes": boxes})
    return items


def split_items(items, development, seed):
    groups = group_duplicates(items)
    representatives = [g[0] for g in groups]
    if not 1 <= development < len(representatives):
        raise ValueError("Development size must leave nonempty holdout")
    # One deterministic representative, chosen by filename, not detector behavior.
    shuffled = sorted(representatives, key=lambda x: x["name"])
    random.Random(seed).shuffle(shuffled)
    dev = shuffled[:development]; holdout = shuffled[development:]
    duplicates = [[x["name"] for x in group] for group in groups if len(group) > 1]
    return dev, holdout, duplicates


def write_json(path, obj):
    path.write_text(json.dumps(obj, indent=2, allow_nan=False), encoding="utf-8")


def prepare(a):
    root = a.images.resolve()
    items = read_archive(a.archive, root)
    dev, holdout, duplicates = split_items(items, a.development, a.seed)
    common = {"dataset": "DAWN v3 Rain", "archive_sha256": file_digest(a.archive),
              "classes": list(CLASSES), "images_root": str(root), "seed": a.seed,
              "duplicate_rule": "SHA256 or 64-bit dHash distance <=4, transitive groups; lexically first representative",
              "annotation_format": "published Pascal VOC XML pixel xyxy (no coordinate shift)",
              "official_test_split": False, "source_images": len(items)}
    out = Path("outputs/detection_d2_dawn") / datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    out.mkdir(parents=True, exist_ok=False)
    for name, group in (("development", dev), ("holdout", holdout)):
        write_json(out / f"{name}_manifest.json", {**common, "split": name, "items": group})
    report = {**common, "source_boxes": counts(items), "duplicate_groups": duplicates,
              "excluded_duplicate_images": len(items)-len(dev)-len(holdout),
              "development_images": len(dev), "development_boxes": counts(dev),
              "holdout_images": len(holdout), "holdout_boxes": counts(holdout),
              "status": "prepared", "training_performed": False}
    write_json(out / "prepare_report.json", report)
    print(json.dumps(report, indent=2)); print("Output:", out)


def score(items, predictions):
    curves = {c: ranked_matches(items, predictions, c) for c in CLASSES}
    classes = {c: {"gt": n, "ap50_retained": ap101(n, curve)} for c, (n,curve) in curves.items()}
    valid = [v["ap50_retained"] for v in classes.values() if v["ap50_retained"] is not None]
    sweep = {}
    for threshold in THRESHOLDS:
        tp = fp = n = 0
        for k, curve in curves.values():
            n += k
            tp += sum(t for s,t,f in curve if s >= threshold)
            fp += sum(f for s,t,f in curve if s >= threshold)
        sweep[str(threshold)] = prf(tp, fp, n-tp)
    return {"images":len(items), "classes_with_gt":len(valid),
            "map50_retained":statistics.mean(valid) if valid else None,
            "per_class":classes, "threshold_sweep":sweep}


def validate_development(manifest):
    if (manifest.get("dataset") != "DAWN v3 Rain" or manifest.get("split") != "development" or
        manifest.get("classes") != list(CLASSES)):
        raise ValueError("Use the DAWN development manifest; holdout must remain untouched")
    items = manifest["items"]
    if not items or len({x["name"] for x in items}) != len(items):
        raise ValueError("Empty or duplicate manifest items")
    root = Path(manifest["images_root"])
    for item in items:
        name = item["name"]
        if Path(name).name != name or "\\" in name or file_digest(root/name) != item["image_sha256"]:
            raise ValueError(f"Unsafe or changed manifest image: {name}")
    return items, root


def benchmark(a):
    manifest = json.loads(a.manifest.read_text(encoding="utf-8"))
    items, root = validate_development(manifest)
    import torch
    from vision.detection.faster_rcnn_adapter import FasterRCNNDetector
    from vision.detection.ssdlite_adapter import SSDLiteDetector
    if a.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable")
    out = a.manifest.parent / ("benchmark_" + datetime.now().strftime("%Y%m%d_%H%M%S_%f"))
    out.mkdir(exist_ok=False)
    details=[]
    with (out/"predictions.jsonl").open("w",encoding="utf-8") as stream:
        for variant in a.variants:
            detector = (SSDLiteDetector(device=a.device) if variant=="ssdlite" else
                        FasterRCNNDetector(device=a.device,variant=variant))
            predictions={}; times=[]; memory=[]
            try:
                detector.warmup(iterations=2)
                for i,item in enumerate(items,1):
                    name=item["name"]
                    result, annotated = detector.detect(str(root/name), threshold=.01)
                    del annotated
                    if list(result["image_size"]) != [item["width"],item["height"]]:
                        raise RuntimeError("Detection geometry mismatch")
                    det=[{"class_name":d["class_name"],"confidence":float(d["confidence"]),
                          "bbox":clip_box(d["bbox"],item["width"],item["height"])}
                         for d in result["detections"] if d["class_name"] in CLASSES]
                    predictions[name]=det; times.append(result["inference_ms"])
                    if result["peak_gpu_allocated_mib"] is not None:
                        memory.append(result["peak_gpu_allocated_mib"])
                    stream.write(json.dumps({"variant":variant,"name":name,"detections":det,
                                             "inference_ms":times[-1]},allow_nan=False)+"\n")
                    stream.flush()
                    if i%10==0 or i==len(items): print(f"{variant} | {i}/{len(items)}",flush=True)
                report={"variant":variant,"mean_inference_ms":statistics.mean(times),
                        "median_inference_ms":statistics.median(times),
                        "peak_gpu_allocated_mib":max(memory) if memory else None,
                        "rainy":score(items,predictions)}
                details.append(report)
                print(variant,"retained mAP50:",report["rainy"]["map50_retained"],flush=True)
            finally:
                del detector; gc.collect()
                if a.device=="cuda": torch.cuda.empty_cache()
    write_json(out/"summary.json",{"status":"completed","dataset":manifest["dataset"],
               "split":"development","classes":list(CLASSES),"models":details,
               "restoration_applied":False,"training_performed":False,"holdout_used":False,
               "ap_protocol":"101-point AP at IoU=.50 using retained predictions >=.01, not official COCO AP",
               "precision_recall_protocol":"micro class-aware one-to-one IoU=.50; outside target classes not scored"})
    print("Status: completed | Output:",out)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    sub=p.add_subparsers(dest="command",required=True)
    a=sub.add_parser("prepare")
    a.add_argument("--archive", type=Path, required=True)
    a.add_argument("--images", type=Path, default=Path("datasets/DAWN/rain_v3/images"))
    a.add_argument("--development",type=int,default=120)
    a.add_argument("--seed",type=int,default=42)
    b=sub.add_parser("benchmark")
    b.add_argument("--manifest",type=Path,required=True)
    b.add_argument("--device",choices=["cuda","cpu"],default="cuda")
    b.add_argument("--variants",nargs="+",choices=VARIANTS,default=list(VARIANTS))
    args=p.parse_args()
    if args.command=="prepare": prepare(args)
    else:
        if len(set(args.variants))!=len(args.variants): p.error("Variants must be unique")
        benchmark(args)


if __name__=="__main__": main()
