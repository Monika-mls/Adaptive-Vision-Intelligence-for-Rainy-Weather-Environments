"""Descriptive, class-aware comparison of detector predictions (not ground truth)."""
import math
from statistics import mean


def validate_box(box):
    box = tuple(float(v) for v in box)
    if len(box) != 4 or not all(math.isfinite(v) for v in box):
        raise ValueError('Expected four finite xyxy coordinates')
    if box[2] <= box[0] or box[3] <= box[1]:
        raise ValueError('Degenerate bounding box')
    return box


def box_iou(a, b):
    a, b = validate_box(a), validate_box(b)
    overlap = max(0, min(a[2], b[2])-max(a[0], b[0])) * max(0, min(a[3], b[3])-max(a[1], b[1]))
    union = (a[2]-a[0])*(a[3]-a[1])+(b[2]-b[0])*(b[3]-b[1])-overlap
    return overlap/union


def compare_predictions(before, after, iou_threshold=0.5):
    """Greedy descending-IoU matching, with deterministic index tie breaks."""
    if not math.isfinite(iou_threshold) or not 0 < iou_threshold <= 1:
        raise ValueError('IoU threshold must be in (0, 1]')
    for item in [*before, *after]:
        validate_box(item['bbox'])
        if not 0 <= float(item['confidence']) <= 1:
            raise ValueError('Invalid confidence')
        if type(item['class_id']) is not int or item['class_id'] <= 0:
            raise ValueError('Invalid class ID')
        if not isinstance(item['class_name'], str) or not item['class_name']:
            raise ValueError('Invalid class name')
    candidates = []
    for i, a in enumerate(before):
        for j, b in enumerate(after):
            if a['class_id'] == b['class_id'] and a['class_name'] == b['class_name']:
                overlap = box_iou(a['bbox'], b['bbox'])
                if overlap >= iou_threshold:
                    candidates.append((-overlap, i, j))
    used_a, used_b, matches = set(), set(), []
    for negative_iou, i, j in sorted(candidates):
        if i in used_a or j in used_b:
            continue
        used_a.add(i)
        used_b.add(j)
        matches.append({'before_index': i, 'after_index': j, 'class_name': before[i]['class_name'], 'iou': -negative_iou, 'before_confidence': before[i]['confidence'], 'after_confidence': after[j]['confidence'], 'confidence_delta': float(after[j]['confidence'])-float(before[i]['confidence'])})
    lost = [i for i in range(len(before)) if i not in used_a]
    new = [j for j in range(len(after)) if j not in used_b]
    return {'before_count': len(before), 'after_count': len(after), 'count_delta': len(after)-len(before), 'matched_count': len(matches), 'new_count': len(new), 'lost_count': len(lost), 'matches': matches, 'new_indices': new, 'lost_indices': lost, 'mean_matched_iou': mean(m['iou'] for m in matches) if matches else None, 'mean_matched_confidence_delta': mean(m['confidence_delta'] for m in matches) if matches else None, 'iou_threshold': iou_threshold, 'matching_method': 'greedy_descending_iou', 'ground_truth_available': False}
