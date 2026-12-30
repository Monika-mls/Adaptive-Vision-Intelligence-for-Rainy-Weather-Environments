"""Whole-image + overlapping-crop detections; no retraining or model changes.

 All boxes use original image coordinates, xyxy, and class_name/confidence.
 The caller supplies the existing detector's inference callback. This module
 does not change the production detector or imply that confidence is accuracy.
"""
from pathlib import Path
import math
from tempfile import TemporaryDirectory

from PIL import Image

TILE_FRACTION = .625       # four crops, 25% overlap in original dimension
TILE_MIN_SCORE = .10       # reject low-confidence crop proposals before merging
TILE_SCORE_FACTOR = .90    # fixed conservative weighting, not probability calibration
NMS_IOU = .55
EDGE_FRACTION = .02


def tile_regions(width, height):
    if width < 2 or height < 2:
        raise ValueError("Image dimensions must be at least 2")
    tw = min(width, max(2, math.ceil(width * TILE_FRACTION)))
    th = min(height, max(2, math.ceil(height * TILE_FRACTION)))
    # dict preserves order and removes duplicates for tiny images
    return list(dict.fromkeys((x,y,x+tw,y+th)
                for y in (0,height-th) for x in (0,width-tw)
                if (tw,th)!=(width,height)))


def iou(a, b):
    w=max(0.,min(a[2],b[2])-max(a[0],b[0]))
    h=max(0.,min(a[3],b[3])-max(a[1],b[1]))
    intersection=w*h
    aa=max(0.,a[2]-a[0])*max(0.,a[3]-a[1])
    bb=max(0.,b[2]-b[0])*max(0.,b[3]-b[1])
    union=aa+bb-intersection
    return intersection/union if union else 0.


def normalize(d, size):
    width,height=size
    raw=d["bbox"]
    if isinstance(raw,dict):
        raw=[raw[k] for k in ("x1","y1","x2","y2")]
    box=[float(v) for v in raw]
    score=float(d["confidence"])
    if len(box)!=4 or not all(math.isfinite(v) for v in box) or not math.isfinite(score) or not 0<=score<=1:
        raise ValueError("Invalid detector output")
    box=[max(0.,min(width,box[0])),max(0.,min(height,box[1])),
         max(0.,min(width,box[2])),max(0.,min(height,box[3]))]
    if box[2]<=box[0] or box[3]<=box[1]:
        return None
    if not isinstance(d["class_name"],str) or not d["class_name"]:
        raise ValueError("Invalid class name")
    return {**d,"bbox":box,"confidence":score}


def map_tile_detection(d, region, size):
    """Discard boxes clipped at artificial crop edges, translate the rest."""
    x0,y0,x1,y1=region
    width,height=size
    tw,th=x1-x0,y1-y0
    d=normalize(d,(tw,th))
    if d is None or d["confidence"]<TILE_MIN_SCORE:
        return None
    a,b,c,e=d["bbox"]
    margin=max(2.,min(tw,th)*EDGE_FRACTION)
    if ((x0>0 and a<=margin) or (y0>0 and b<=margin)
        or (x1<width and c>=tw-margin) or (y1<height and e>=th-margin)):
        return None
    return {**d,"bbox":[a+x0,b+y0,c+x0,e+y0],
            "source":"tile","tile_region":list(region),
            "native_confidence":d["confidence"],
            "confidence":d["confidence"]*TILE_SCORE_FACTOR}


def nms(detections, size, threshold=NMS_IOU):
    """Classwise NMS, preserving one actual box and its score; no score boost."""
    ordered=[]
    for d in detections:
        n=normalize(d,size)
        if n is not None:
            ordered.append(n)
    ordered.sort(key=lambda d:-d["confidence"])  # stable: ties favor earlier input
    retained=[]
    for d in ordered:
        if any(o["class_name"]==d["class_name"] and iou(o["bbox"],d["bbox"])>=threshold
               for o in retained):
            continue
        retained.append(d)
    return retained


def collect_tiles(image_path, predict):
    """Predict each crop sequentially with a reused model.
    predict(path, (width,height)) -> (list of detections, inference_ms, peak_mib).
    """
    candidates=[];times=[];peaks=[]
    with Image.open(image_path) as im:
        rgb=im.convert("RGB")
    size=rgb.size
    with TemporaryDirectory(prefix="avi_tiles_") as tmp:
        path=Path(tmp)/"tile.png"
        for region in tile_regions(*size):
            crop=rgb.crop(region)
            # Encode losslessly; no persistent tile image dataset.
            crop.save(path)
            detections,ms,peak=predict(path,crop.size)
            times.append(float(ms))
            if peak is not None: peaks.append(float(peak))
            for d in detections:
                mapped=map_tile_detection(d,region,size)
                if mapped is not None: candidates.append(mapped)
    return candidates,{"tile_calls":len(times),"tile_inference_ms":sum(times),
                       "peak_gpu_allocated_mib":max(peaks) if peaks else None}


def merge_tiled(whole, tiles, size):
    tagged=[{**d,"source":"whole"} for d in whole]
    if not tiles:
        return [q for d in tagged if (q:=normalize(d,size)) is not None]
    return nms(tagged+list(tiles),size)


def combine_views(raw, restored, size, identical=False):
    """Proposed separate evidence view for pixel-aligned original/restored frames.
    No guarantee of correctness; same class only; do not fuse misaligned geometry.
    """
    tagged_raw=[{**d,"evidence_view":"original"} for d in raw]
    if identical:
        return [q for d in tagged_raw if (q:=normalize(d,size)) is not None]
    tagged_restored=[{**d,"evidence_view":"restored"} for d in restored]
    return nms(tagged_raw+tagged_restored,size)
