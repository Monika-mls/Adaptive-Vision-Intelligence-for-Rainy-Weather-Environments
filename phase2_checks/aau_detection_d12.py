"""D12: inference-only small-object enhancement on reused AAU development set."""
import argparse
import gc
import json
import statistics
from collections import Counter
from datetime import datetime
from pathlib import Path

from phase2_checks import aau_detection_d7 as d7
from phase2_checks.aau_detection_final import load_d7, model_digest, D7_HASHES
from vision.detection import multiscale as ms

BASE_MODEL_SHA="a31372be6afbc572736322ba817e0c4f8f3b8674864dec5c398e052643fe2af9"


def load_predictions(run):
    before={};after={}
    for line in (run/"predictions.jsonl").read_text(encoding="utf-8").splitlines():
        row=json.loads(line)
        d7.require(row["condition"] in ("raw","restored"),"Unexpected D7 condition")
        dest=before if row["condition"]=="raw" else after
        d7.require(row["image_id"] not in dest,"Duplicate prediction entry")
        dest[row["image_id"]]=row["detections"]
    return before,after


def metrics(items, preds):
    return {"mask_aware":d7.evaluate(items,preds,True),
            "strict_all_boxes":d7.evaluate(items,preds,False)}


def deltas(new, old):
    out={}
    for protocol in new:
        a,b=new[protocol],old[protocol]
        out[protocol]={"map50":a["map50_retained"]-b["map50_retained"],
                       **{k:a["at_0.5"][k]-b["at_0.5"][k] for k in ("tp","fp","fn","precision","recall","f1")}}
    return out


def development_gate(delta, reference=.01):
    """For a candidate optional mode, require >=1 pp AP and non-lower F1,
    and no regression on the strict protocol. This is NOT a deployment/test gate.
    """
    a=delta["mask_aware"];b=delta["strict_all_boxes"]
    return (a["map50"]>=reference and a["f1"]>=0 and b["map50"]>=0 and b["f1"]>=0)


def evaluate_all(items, predictions):
    scores={name:metrics(items,p) for name,p in predictions.items()}
    comparisons={
        "tiled_original_vs_original":deltas(scores["tiled_original"],scores["original"]),
        "tiled_restored_vs_restored":deltas(scores["tiled_restored"],scores["restored"]),
        "combined_whole_vs_original":deltas(scores["combined_whole"],scores["original"]),
        "combined_whole_vs_restored":deltas(scores["combined_whole"],scores["restored"]),
        "combined_tiled_vs_original":deltas(scores["combined_tiled"],scores["original"]),
        "combined_tiled_vs_restored":deltas(scores["combined_tiled"],scores["restored"]),
        "combined_tiled_vs_tiled_original":deltas(scores["combined_tiled"],scores["tiled_original"]),
        "combined_tiled_vs_tiled_restored":deltas(scores["combined_tiled"],scores["tiled_restored"]),
    }
    gates={k:development_gate(v) for k,v in comparisons.items()}
    return scores,comparisons,gates


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root",type=Path,default=Path("datasets/aau_rainsnow"))
    parser.add_argument("--audit",type=Path,required=True)
    parser.add_argument("--d7-run",type=Path,required=True)
    parser.add_argument("--device",choices=("cpu","cuda"),default="cuda")
    args=parser.parse_args()
    import torch, torchvision
    from vision.pipeline.adaptive_vision import make_detector, clear_memory
    from phase2_checks.dawn_detection_d3 import pipeline_fingerprints

    root=args.root.resolve(); audit=args.audit.resolve(); run=args.d7_run.resolve()
    d7.require(args.device!="cuda" or torch.cuda.is_available(),"CUDA unavailable")
    items,notes=d7.prepare(root,audit)
    paths,routes,baseline=load_d7(root,audit,run,items,pipeline_fingerprints(),torch,torchvision,args.device)
    base_raw,base_restored=load_predictions(run)
    out=(Path("outputs/aau_detection_d12")/datetime.now().strftime("%Y%m%d_%H%M%S_%f")).resolve()
    out.mkdir(parents=True,exist_ok=False)
    plan={"dataset":"AAU RainSnow","split":"reused development/validation only","images":len(items),
          "d7_hashes":D7_HASHES,"d7_run":str(run),"image_ids":[i["id"] for i in items],
          "detector":"high pretrained Faster R-CNN MobileNetV3-Large FPN",
          "base_model_sha256":BASE_MODEL_SHA,"device":args.device,"operating_threshold":d7.OPERATING,
          "retention":d7.RETENTION,"tile_fraction":ms.TILE_FRACTION,"tile_min_score":ms.TILE_MIN_SCORE,
          "tile_score_factor":ms.TILE_SCORE_FACTOR,"edge_fraction":ms.EDGE_FRACTION,"nms_iou":ms.NMS_IOU,
          "script_sha256":d7.digest(__file__),"multiscale_sha256":d7.digest(ms.__file__),
          "training_performed":False,"holdout_opened":False,"deployment_changed":False}
    d7.write_json(out/"plan.json",plan)
    print("Output:",out,flush=True)
    predictions={"original":base_raw,"restored":base_restored,
                 "tiled_original":{},"tiled_restored":{},"combined_whole":{},"combined_tiled":{}}
    stats=[]
    detector=make_detector("high",args.device)
    try:
        d7.require(model_digest(detector.model)==BASE_MODEL_SHA,"Base detector weights differ from prior validated run")
        detector.model.eval()
        def predict(path,size):
            return d7.detect(detector,path,{"width":size[0],"height":size[1]})

        with (out/"predictions.jsonl").open("w",encoding="utf-8") as f:
            for j,item in enumerate(items,1):
                iid=item["id"];size=(item["width"],item["height"])
                source=root/"images"/d7.safe_relative(item["name"])
                raw_tiles, raw_stats=ms.collect_tiles(source,predict)
                bypass=routes[iid]=="bypass"
                if bypass:
                    restored_tiles=raw_tiles
                    restored_stats={"tile_calls":0,"tile_inference_ms":0.,"peak_gpu_allocated_mib":None}
                else:
                    restored_tiles,restored_stats=ms.collect_tiles(paths[iid],predict)
                before=ms.merge_tiled(base_raw[iid],raw_tiles,size)
                after=(before if bypass else ms.merge_tiled(base_restored[iid],restored_tiles,size))
                predictions["tiled_original"][iid]=before
                predictions["tiled_restored"][iid]=after
                predictions["combined_whole"][iid]=ms.combine_views(base_raw[iid],base_restored[iid],size,bypass)
                predictions["combined_tiled"][iid]=ms.combine_views(before,after,size,bypass)
                stat={"image_id":iid,"route":routes[iid],"original":raw_stats,"restored":restored_stats}
                stats.append(stat)
                for name,values in predictions.items():
                    f.write(json.dumps({"image_id":iid,"mode":name,"route":routes[iid],"detections":values[iid]},
                                       allow_nan=False)+"\n")
                if j==1 or j%10==0 or j==len(items):
                    print(f"Tiled detection {j}/{len(items)} | {routes[iid]}",flush=True)
    finally:
        detector.model=None;del detector
        gc.collect();clear_memory(args.device)
    scores,comparisons,gates=evaluate_all(items,predictions)
    # Confirm the cached reference scores match D7's already-reconstructed result.
    for name,condition in (("original","raw"),("restored","restored")):
        d7.require(scores[name]["mask_aware"]==baseline["mask_aware"][condition],"D7 mask-aware reference mismatch")
        d7.require(scores[name]["strict_all_boxes"]==baseline["strict_all_boxes"][condition],"D7 strict reference mismatch")
    active=[i for i in items if routes[i["id"]]!="bypass"]
    active_metrics=None
    if active:
        active_metrics={name:metrics(active,p) for name,p in predictions.items()}
    timings={}
    for condition in ("original","restored"):
        rows=[r[condition] for r in stats]
        peaks=[v["peak_gpu_allocated_mib"] for v in rows if v["peak_gpu_allocated_mib"] is not None]
        timings[condition]={"tile_calls":sum(v["tile_calls"] for v in rows),
                            "mean_extra_inference_ms_per_frame":statistics.mean(v["tile_inference_ms"] for v in rows),
                            "peak_gpu_allocated_mib":max(peaks) if peaks else None}
    report={"status":"completed","images":len(items),"routes":dict(Counter(routes.values())),
            "metrics":scores,"delta":comparisons,"development_gate":gates,
            "active_restoration_only":{"images":len(active),"metrics":active_metrics},
            "extra_tile_timing":timings,
            "limitations":["Reused AAU development set, not an independent test; holdout not opened.",
                          "Only six traffic classes scored; handbag and umbrella are not covered by AAU ground truth.",
                          "Extra inference latency; detector calls sequential; no new weights.",
                          "Crop confidence multiplicative weight is heuristic and not calibrated probability.",
                          "Combined evidence is classwise NMS, not verified truth; no confidence boosting.",
                          "Most frames use bypass, and active-restoration subgroup is small."],
            "deployment_changed":False,"training_performed":False,"holdout_used":False}
    d7.write_json(out/"summary.json",report)
    for name,score in scores.items():
        m=score["mask_aware"]
        print(f"{name:20s} mAP50={m['map50_retained']:.4f} F1={m['at_0.5']['f1']:.4f}",flush=True)
    print("Development gate:",gates,flush=True)
    print("Output:",out,"\nStatus: completed",flush=True)


if __name__=="__main__": main()
