"""Sequential application-like profiling; no training or reference metrics."""
import argparse
import csv
import gc
import hashlib
import json
import statistics
import time
from datetime import datetime
from pathlib import Path

import torch
from vision.pipeline.adaptive_vision import run_pipeline

ROOT = Path(__file__).resolve().parents[1]
MANIFEST = ROOT / "datasets/severity_phase2/finalized/20261129_150405_836145/severity_phase2.csv"
EXPECTED = "bf281ac4eca184dc12a0ab4dc7c3ec2c66b95ed3eb73adfae1f8fb70e48f2e97"
ROUTES = {"No Rain": "bypass", "Light": "prenet", "Medium": "swal", "Heavy": "restormer"}

def resolve(value):
    path = Path(value)
    for candidate in (ROOT / path, ROOT / "datasets" / path):
        if candidate.is_file():
            return candidate.resolve()
    raise FileNotFoundError(value)

def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--device", choices=["cuda", "cpu"], default="cuda")
    p.add_argument("--repeats", type=int, default=2)
    args = p.parse_args()
    if args.repeats < 1:
        p.error("repeats must be positive")
    if args.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable")
    if digest(MANIFEST) != EXPECTED:
        raise RuntimeError("Manifest hash mismatch")
    with MANIFEST.open(encoding="utf-8-sig", newline="") as f:
        samples = [r for r in csv.DictReader(f)
                   if r["split"] == "validation"
                   and r["scene_group_id"] == "RealRain-1k:1110"]
    if len(samples) != 4 or {r["severity"] for r in samples} != set(ROUTES):
        raise RuntimeError("Expected exactly four severity variants")
    paths = {r["severity"]: resolve(r["image_path"]) for r in samples}
    out = ROOT / "outputs/adaptive_pipeline_profiling" / datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    out.mkdir(parents=True, exist_ok=False)
    rows = []
    error = None
    def sync():
        if args.device == "cuda":
            torch.cuda.synchronize()
    def save():
        if rows:
            with (out / "per_run.csv").open("w", encoding="utf-8", newline="") as f:
                w = csv.DictWriter(f, fieldnames=list(rows[0]))
                w.writeheader()
                w.writerows(rows)
    try:
        for rep in range(1, args.repeats + 1):
            for severity, expected in ROUTES.items():
                # Reverse condition order on alternating repeats.
                for detection in ([False, True] if rep % 2 else [True, False]):
                    gc.collect()
                    if args.device == "cuda":
                        torch.cuda.empty_cache()
                    sync()
                    started = datetime.now().isoformat()
                    start = time.perf_counter()
                    result = run_pipeline(paths[severity], device=args.device,
                                          policy="original", detection=detection,
                                          detector_variant="high")
                    sync()
                    elapsed = time.perf_counter() - start
                    r = result["report"]
                    s = r["severity"]
                    decision = s["decision"]
                    rest = r["restoration"] or {}
                    det = r["detection"] or {}
                    before, after = det.get("before", {}), det.get("after", {})
                    if r["status"] != "completed" or decision["selected_model"] != expected:
                        raise RuntimeError(f"Unexpected route: {severity}, {decision}")
                    if r["reference_metrics"] is not None:
                        raise RuntimeError("Unexpected reference evaluation")
                    if bool(det) != detection:
                        raise RuntimeError("Detection setting mismatch")
                    peaks = [x.get("peak_gpu_allocated_mib") for x in (s, rest, before, after)]
                    peaks = [x for x in peaks if x is not None]
                    row = dict(repeat=rep, severity=severity, detection=detection,
                               started_at=started, finished_at=datetime.now().isoformat(),
                               model=decision["selected_model"], confidence=decision["confidence"],
                               wall_seconds=elapsed, pipeline_seconds=r["total_seconds"],
                               severity_load_seconds=s["model_load_seconds"],
                               severity_inference_seconds=s["inference_seconds"],
                               restoration_load_seconds=rest.get("model_load_seconds"),
                               restoration_inference_seconds=rest.get("inference_seconds"),
                               restoration_total_seconds=rest.get("total_seconds", 0.0),
                               detector_load_seconds=before.get("model_load_seconds"),
                               detector_before_seconds=before.get("inference_seconds"),
                               detector_after_seconds=after.get("inference_seconds"),
                               max_reported_stage_allocated_mib=max(peaks) if peaks else None,
                               tile_count=rest.get("tile_count"),
                               cuda_oom_fallback=rest.get("cuda_oom_fallback"))
                    name = f"{rep}_{expected}_{int(detection)}.json"
                    (out / name).write_text(json.dumps(r, indent=2, allow_nan=False), encoding="utf-8")
                    rows.append(row)
                    save()
                    print(f"{len(rows)}/{args.repeats*8} {severity} detection={detection}: {elapsed:.3f}s", flush=True)
                    del result
    except Exception as exc:
        error = repr(exc)
        raise
    finally:
        summaries = []
        for severity in ROUTES:
            for detection in (False, True):
                group = [r for r in rows if r["severity"] == severity and r["detection"] == detection]
                if group:
                    times = [r["wall_seconds"] for r in group]
                    summaries.append(dict(severity=severity, detection=detection, runs=len(group),
                                          median_wall_seconds=statistics.median(times),
                                          min_wall_seconds=min(times), max_wall_seconds=max(times)))
        preserved = digest(MANIFEST) == EXPECTED
        report = dict(status="completed" if error is None and preserved and len(rows)==args.repeats*8 else "failed",
                      error=error, expected=args.repeats*8, completed=len(rows), device=args.device,
                      torch_version=str(torch.__version__), manifest_preserved=preserved,
                      reference_metrics_enabled=False, training_performed=False,
                      independent_test_validated=False, summaries=summaries,
                      limitations=["One development scene with four severity variants.",
                                   "Models follow existing pipeline loading/unloading behavior.",
                                   "No extra full-pipeline warmup; first request retained.",
                                   "Reported stage peak maximum is not a whole-process GPU peak.",
                                   "Wall timing excludes API upload, image serialization and network transfer."])
        (out / "report.json").write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf-8")
        print("Output:", out, "\nStatus:", report["status"])
    if report["status"] != "completed":
        raise SystemExit(1)

if __name__ == "__main__":
    main()
