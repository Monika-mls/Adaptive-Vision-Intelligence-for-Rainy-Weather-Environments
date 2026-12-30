"""Original-first detection fusion for pixel-aligned image pairs.

Detections copied from the original are not detections made by restoration.
The policy does not manufacture or boost confidence scores.
"""
import math

def iou(a, b):
    inter = max(0., min(a[2],b[2])-max(a[0],b[0])) * max(0., min(a[3],b[3])-max(a[1],b[1]))
    union = (a[2]-a[0])*(a[3]-a[1])+(b[2]-b[0])*(b[3]-b[1])-inter
    return inter/union if union > 0 else 0.


def fuse_original_first(original, restored, operating=.5, restoration_min=.65,
                        identical=False):
    """Preserve all original predictions; admit only strong nonconflicting new evidence.

    All original scores remain intact, including sub-threshold predictions for
    offline AP evaluation. Strong restored-only candidates replace weaker
    original boxes of the same class where they correspond, rather than
    creating duplicate predictions. High-confidence original boxes are
    never displaced; geometrically conflicting high-confidence original
    classes block a restored proposal. This heuristic is not calibration.
    """
    if not (math.isfinite(operating) and math.isfinite(restoration_min)
            and 0 <= operating <= 1 and 0 <= restoration_min <= 1):
        raise ValueError('Invalid confidence threshold')
    result = [{**d,'evidence_view':'original'} for d in original]
    if identical:
        return result
    minimum = max(operating, restoration_min)
    for candidate in sorted(restored, key=lambda d:-d['confidence']):
        if candidate['confidence'] < minimum:
            continue
        label = candidate['class_name']; box = candidate['bbox']
        overlaps = [(i, d, iou(box,d['bbox'])) for i,d in enumerate(result)]
        if any(d['confidence'] >= operating and
               ((d['class_name']==label and v>=.5) or
                (d['class_name']!=label and v>=.7))
               for i,d,v in overlaps):
            continue
        weak = {i for i,d,v in overlaps if d['class_name']==label and v>=.5
                and d['confidence']<operating}
        result = [d for i,d in enumerate(result) if i not in weak]
        result.append({**candidate,'evidence_view':'restored'})
    return sorted(result,key=lambda d:-d['confidence'])
