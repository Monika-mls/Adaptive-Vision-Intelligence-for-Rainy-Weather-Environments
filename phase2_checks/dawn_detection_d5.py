"""D5: locked, paired independent DAWN holdout evaluation of D4 epoch 2."""
import argparse
import json
import statistics
from collections import Counter
from datetime import datetime
from pathlib import Path

from PIL import ImageChops
from phase2_checks.dawn_detection_d2 import CLASSES, counts, digest, file_digest, score, validate_development
from phase2_checks.dawn_detection_d3 import (
    MAP, make_plan, pipeline_fingerprints, restore_one, write_json,
)
from phase2_checks.dawn_detection_d3b import load_pair, detect

# These IDs lock the uploaded, verified D4 experiment and the original D2 split.
D4_PLAN_SHA = "3d87d3c19a7dcdb72fd196b6438bab6185ecababcd893a6ca9891e504f753cb4"
D4_SUMMARY_SHA = "d1b05cc2886c858e2eb6a9e5dfd84260589fd845d6503221cc1c813bd107b097"
D4_HEAD_SHA = "9e2cd793f0b21bddc55dcbdfdf69c5049a0da4e7c4c0a23b79e8ea0aa37adfc7"
D3_PLAN_SHA = "f124f93dd9b4cac39485a0fa873eb2c71b3f1df88a41f56f4818e675dc24040a"
DEV_SHA = "46512f7d4a136311538942f60ad0e6b27bf993b9380c27e1580727ad7155fced"
# Canonical holdout item hash independently reconstructed from original DAWN archive.
HOLDOUT_ITEMS_SHA = "6c385209d0bcac06effd9ff5ff0da8185b458f2bfb637655559d8837ce762839"
EXPECTED_CHECKPOINTS = {
    "prenet": "cb9b743bb33cf6e5c56ba45f8ade93add46266dea9fa582e1934dc5eed942333",
    "swal": "93bc2d7d8d75c352b168f901a0d0ecf334c5b88c905b40ce28fe6e3f2d626d1c",
    "restormer": "d56ba9213445a6377cfd6f967ab3bdaac189fa630bdbbc0c45b2664eda954120",
}
MODELS = ("pretrained", "fine_tuned")
CONDITIONS = ("raw", "restored")


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def check_hash(path, expected):
    if file_digest(path) != expected:
        raise RuntimeError(f"Locked artifact changed: {path}")


def canonical_items_hash(items):
    return digest(json.dumps(items, sort_keys=True, separators=(",", ":")).encode("utf-8"))


def reject_overlap(dev, holdout):
    if len({i["name"] for i in holdout}) != len(holdout):
        raise RuntimeError("Duplicate holdout names")
    for a in holdout:
        for b in dev:
            if (a["name"] == b["name"] or a["image_sha256"] == b["image_sha256"]
                    or (a["dhash"] ^ b["dhash"]).bit_count() <= 4):
                raise RuntimeError("Exact or near-duplicate split overlap")


def validate_inputs(dev_path, holdout_path, d4, device):
    check_hash(dev_path, DEV_SHA)
    check_hash(d4/"plan.json", D4_PLAN_SHA)
    check_hash(d4/"summary.json", D4_SUMMARY_SHA)
    check_hash(d4/"best_head.pt", D4_HEAD_SHA)
    plan = read_json(d4/"plan.json")
    summary = read_json(d4/"summary.json")
    if (plan["manifest_sha256"] != DEV_SHA or summary["status"] != "completed"
            or summary["holdout_used"] or summary["best_epoch"] != 2
            or summary["best_head_sha256"] != D4_HEAD_SHA or plan["device"] != device):
        raise RuntimeError("D4 lock mismatch")
    d3 = Path(plan["d3_run"])
    check_hash(d3/"plan.json", D3_PLAN_SHA)
    d3plan = read_json(d3/"plan.json")
    if d3plan["pipeline_fingerprints"] != pipeline_fingerprints():
        raise RuntimeError("Production source or known checkpoint changed since D3")
    # Check every previously used restoration weight before holdout inference.
    checkpoint_paths = {}
    for record in read_json(d3/"restoration_reports_119.json"):
        route = record["selected_model"]
        if route == "bypass":
            continue
        ck = record["restoration_checkpoint"]
        if ck is None or ck["sha256"] != EXPECTED_CHECKPOINTS.get(route):
            raise RuntimeError("D3 restoration provenance mismatch")
        checkpoint_paths[route] = Path(ck["path"])
    if set(checkpoint_paths) != set(EXPECTED_CHECKPOINTS):
        raise RuntimeError("Missing restoration checkpoint provenance")
    for route, path in checkpoint_paths.items():
        check_hash(path, EXPECTED_CHECKPOINTS[route])

    dev_manifest = read_json(dev_path)
    dev, root = validate_development(dev_manifest)
    h = read_json(holdout_path)
    for key, value in dev_manifest.items():
        if key not in ("items", "split") and h.get(key) != value:
            raise RuntimeError(f"Holdout metadata mismatch: {key}")
    if (h.get("split") != "holdout" or h.get("seed") != 42
            or h.get("classes") != list(CLASSES) or len(h["items"]) != 72
            or canonical_items_hash(h["items"]) != HOLDOUT_ITEMS_SHA):
        raise RuntimeError("Use the original untouched 72-image D2 holdout manifest")
    items = h["items"]
    reject_overlap(dev, items)
    for item in items:
        name = item["name"]
        if Path(name).name != name or "\\" in name or file_digest(root/name) != item["image_sha256"]:
            raise RuntimeError(f"Changed or unsafe holdout source: {name}")
    # Same EXIF policy as D3. Original split has 72 orientation-safe images.
    ordered, excluded = make_plan(items, root)
    if excluded or len(ordered) != 72:
        raise RuntimeError("Unexpected holdout geometry; stop rather than alter the locked set")
    dev_names = set(d3plan["plan"])
    train, val = set(plan["train_names"]), set(plan["validation_names"])
    if len(train) != 90 or len(val) != 29 or train & val or train | val != dev_names:
        raise RuntimeError("D4 train/validation split mismatch")
    return ordered, root, plan, summary


def validate_head(payload, plan, summary, categories):
    if payload.get("format") != "avi_dawn_roi_predictor_v1":
        raise RuntimeError("Invalid predictor checkpoint format")
    meta = payload["metadata"]
    expected = {
        "base_model": "Faster R-CNN MobileNetV3-Large High FPN COCO_V1",
        "detector_variant": "high",
        "epoch": 2,
        "categories": list(categories),
        "target_class_ids": summary["target_class_ids"],
        "trainable_params": summary["trainable_params"],
        "plan_sha256": D4_PLAN_SHA,
        "validation_full_restored_map50": summary["best"]["1.0"]["overall"]["map50_retained"],
        "validation_full_restored_f1_at_0.5": summary["best"]["1.0"]["overall"]["threshold_sweep"]["0.5"]["f1"],
    }
    if any(meta.get(k) != v for k, v in expected.items()):
        raise RuntimeError("Predictor checkpoint metadata mismatch")
    return payload["predictor_state_dict"]


def checked_pairs(items, root, out, device, run_pipeline):
    records = {}
    memo = {}
    for index, item in enumerate(items, 1):
        record, path, cached = restore_one(item, root, out, device, run_pipeline, memo)
        route = record["selected_model"]
        if MAP.get(record["predicted_severity"]) != route:
            raise RuntimeError("Adaptive mapping mismatch")
        ck = record["restoration_checkpoint"]
        if route != "bypass" and (not ck or ck["sha256"] != EXPECTED_CHECKPOINTS[route]):
            raise RuntimeError("Holdout restoration checkpoint mismatch")
        raw, restored = load_pair(root/item["name"], path, item)
        if route == "bypass" and ImageChops.difference(raw, restored).getbbox():
            raise RuntimeError("Bypass changed pixels")
        records[item["name"]] = record
        print(f"Restore {index}/{len(items)} | {item['name']} | {route} | cached={cached}", flush=True)
    return records


def evaluate(detector, model_name, items, root, out, records, stream):
    predictions = {c: {} for c in CONDITIONS}
    times = {c: [] for c in CONDITIONS}
    peaks = []
    for index, item in enumerate(items, 1):
        name = item["name"]
        route = records[name]["selected_model"]
        raw, restored = load_pair(root/name, out/"restored"/(Path(name).stem+".png"), item)
        pair = {"raw": raw, "restored": restored}
        order = CONDITIONS if index % 2 else CONDITIONS[::-1]
        cached = None
        for condition in order:
            if route == "bypass" and cached is not None:
                detections, ms = cached, None
            else:
                detections, ms, peak = detect(detector, pair[condition], item)
                times[condition].append(ms)
                if peak is not None:
                    peaks.append(peak)
                if route == "bypass":
                    cached = detections
            predictions[condition][name] = detections
            stream.write(json.dumps({"model": model_name, "condition": condition, "name": name,
                "route": route, "inference_ms": ms, "detections": detections}, allow_nan=False)+"\n")
        print(f"{model_name} | paired {index}/{len(items)} | {name}", flush=True)
    stream.flush()
    timing = {"mean_new_inference_ms": {k: statistics.mean(v) if v else None for k,v in times.items()},
              "new_inferences": sum(len(v) for v in times.values()),
              "peak_gpu_allocated_mib": max(peaks) if peaks else None}
    return predictions, timing


def delta(before, after):
    a, b = before["threshold_sweep"]["0.5"], after["threshold_sweep"]["0.5"]
    return {"map50_retained": after["map50_retained"]-before["map50_retained"],
            **{k: b[k]-a[k] for k in ("tp", "fp", "fn", "precision", "recall", "f1")}}


def summarize(items, records, predictions, timing):
    metrics = {m: {c: score(items, predictions[m][c]) for c in CONDITIONS} for m in MODELS}
    a, b = metrics["pretrained"], metrics["fine_tuned"]
    by_route = {}
    for route in MAP.values():
        group = [i for i in items if records[i["name"]]["selected_model"] == route]
        if group and counts(group):
            by_route[route] = {"images": len(group), "boxes": counts(group),
                "metrics": {m: {c: score(group, predictions[m][c]) for c in CONDITIONS} for m in MODELS}}
    return {"status": "completed", "dataset": "DAWN v3 Rain", "split": "locked local holdout",
            "official_test_split": False, "heldout_images": len(items), "boxes": counts(items),
            "routes": dict(Counter(r["selected_model"] for r in records.values())),
            "policy": "original", "detector": "high", "fine_tuned_epoch": 2,
            "fine_tuned_head_sha256": D4_HEAD_SHA,
            "fixed_operating_threshold": .5, "retention_threshold": .01,
            "ap_protocol": "101-point retained target-class AP at IoU=.50; not official COCO mAP",
            "metrics": metrics, "timing": timing,
            "primary_fine_tuning_effect_on_restored": delta(a["restored"], b["restored"]),
            "secondary_fine_tuning_effect_on_raw": delta(a["raw"], b["raw"]),
            "secondary_restoration_effect_pretrained": delta(a["raw"], a["restored"]),
            "secondary_restoration_effect_fine_tuned": delta(b["raw"], b["restored"]),
            "secondary_end_to_end_effect": delta(a["raw"], b["restored"]),
            "by_route": by_route, "holdout_used": True, "training_performed": False,
            "threshold_or_model_selection_on_holdout": False, "deployment_changed": False,
            "severity_ground_truth_available": False, "reference_metrics_available": False,
            "limitations": ["Local duplicate-screened DAWN holdout, not official benchmark split",
                "Five annotated classes only; imbalanced and small rare-class groups",
                "AP at retention threshold .01, not official COCO AP",
                "No severity ground truth or clean reference; cannot assess severity accuracy or PSNR",
                "Route subgroups observational only; no per-route optimization",
                "No blend sweep or test-driven threshold/model selection"]}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--development-manifest", type=Path, required=True)
    p.add_argument("--holdout-manifest", type=Path, required=True)
    p.add_argument("--d4-run", type=Path, required=True)
    p.add_argument("--device", choices=["cuda", "cpu"], default="cuda")
    p.add_argument("--run-dir", type=Path, help="Resume interrupted restoration with the identical plan")
    args = p.parse_args()
    items, root, d4plan, summary = validate_inputs(args.development_manifest, args.holdout_manifest, args.d4_run, args.device)
    import torch
    import torchvision
    from vision.pipeline.adaptive_vision import run_pipeline, make_detector, clear_memory
    if args.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable")
    if str(torch.__version__) != d4plan["torch"] or str(torchvision.__version__) != d4plan["torchvision"]:
        raise RuntimeError("Torch or torchvision version changed since D4")
    payload = torch.load(args.d4_run/"best_head.pt", map_location="cpu", weights_only=True)
    # CPU metadata preflight. Category order is rechecked against the real detector below.
    validate_head(payload, d4plan, summary, payload["metadata"]["categories"])
    identity = {"dataset": "DAWN v3 Rain", "split": "locked holdout", "device": args.device,
        "holdout_manifest_sha256": file_digest(args.holdout_manifest), "development_manifest_sha256": DEV_SHA,
        "holdout_items_sha256": HOLDOUT_ITEMS_SHA, "d4_plan_sha256": D4_PLAN_SHA, "d4_head_sha256": D4_HEAD_SHA,
        "d3_plan_sha256": D3_PLAN_SHA, "epoch": 2, "policy": "original", "detector": "high",
        "models": list(MODELS), "conditions": list(CONDITIONS), "primary": "fine_tuned_restored vs pretrained_restored",
        "fixed_operating_threshold": .5, "retention_threshold": .01, "items": [i["name"] for i in items],
        "pipeline_fingerprints": pipeline_fingerprints(), "script_sha256": file_digest(Path(__file__)),
        "dependencies": {x: file_digest(Path(__file__).with_name(x)) for x in ("dawn_detection_d3b.py",)}}
    out = args.run_dir.resolve() if args.run_dir else (Path("outputs/detection_d5_dawn")/datetime.now().strftime("%Y%m%d_%H%M%S_%f")).resolve()
    if args.run_dir:
        if (out/"summary.json").exists():
            raise RuntimeError("D5 already completed; do not rerun to tune on holdout")
        if read_json(out/"plan.json") != identity:
            raise RuntimeError("Resume lock mismatch")
    else:
        out.mkdir(parents=True, exist_ok=False)
        write_json(out/"plan.json", identity)
    (out/"restored").mkdir(exist_ok=True)
    (out/"records").mkdir(exist_ok=True)
    print("Output:", out, flush=True)
    print("Locked holdout:", len(items), "| epoch 2 | original policy | no training", flush=True)
    records = checked_pairs(items, root, out, args.device, run_pipeline)
    write_json(out/"restoration_reports.json", list(records.values()))
    clear_memory(args.device)
    predictions = {}
    timing = {}
    temp = out/"predictions.tmp.jsonl"
    with temp.open("w", encoding="utf-8") as stream:
        for model_name in MODELS:
            detector = make_detector("high", args.device)
            try:
                state = validate_head(payload, d4plan, summary, detector.categories)
                if model_name == "fine_tuned":
                    detector.model.roi_heads.box_predictor.load_state_dict(state, strict=True)
                detector.model.eval()
                detector.warmup(iterations=2)
                predictions[model_name], timing[model_name] = evaluate(
                    detector, model_name, items, root, out, records, stream)
            finally:
                detector.model = None
                del detector
                clear_memory(args.device)
    temp.replace(out/"predictions.jsonl")
    report = summarize(items, records, predictions, timing)
    write_json(out/"summary.json", report)
    for m in MODELS:
        for c in CONDITIONS:
            result = report["metrics"][m][c]
            print(f"{m} | {c} | mAP50={result['map50_retained']:.6f} | F1={result['threshold_sweep']['0.5']['f1']:.6f}", flush=True)
    print("Status: completed | Output:", out, flush=True)


if __name__ == "__main__":
    main()
