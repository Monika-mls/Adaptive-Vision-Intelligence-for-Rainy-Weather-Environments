"""Compare actual production adapter with the saved extended evaluation."""
import argparse
import json
from pathlib import Path
from datetime import datetime
from vision.deraining.restormer_production import ProductionRestormer
from phase2_checks.compare_restormer_configurations import load_scene_pairs
from phase2_checks.evaluate_cross_severity import read_rgb, metrics


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--device", choices=["cpu", "cuda"], default="cuda")
    p.add_argument("--scenes", nargs="+", default=["64", "651", "978"])
    args = p.parse_args()
    rows = []
    with ProductionRestormer(args.device) as model:
        for pair in load_scene_pairs(args.scenes):
            rainy = read_rgb(pair["rainy_path"])
            clean = read_rgb(pair["reference_path"])
            result = model.restore(rainy)
            if result["image"].size != rainy.size:
                raise RuntimeError("Unexpected output dimensions")
            row = {"scene_id": pair["scene_id"],
                   "quality": metrics(result["image"], clean),
                   "metadata": result["metadata"]}
            rows.append(row)
            print(json.dumps(row, indent=2), flush=True)
    out = Path("outputs/restormer/production_checks") / datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    out.mkdir(parents=True, exist_ok=False)
    (out / "report.json").write_text(json.dumps({"status":"completed", "results":rows}, indent=2, allow_nan=False), encoding="utf-8")
    print("Output:", out)


if __name__ == "__main__":
    main()
