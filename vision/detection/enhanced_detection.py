"""D12 whole-frame + four overlapping crops, with the existing detector API.

The same model is reused sequentially. All COCO classes are kept; gains
were evaluated only for the six AAU traffic classes, not arbitrary classes.
"""
from time import perf_counter

from vision.detection.multiscale import (
    tile_regions, map_tile_detection, merge_tiled,
)


def enhanced_detect(base_detect, source, threshold, *, load_rgb, draw, summarize):
    start = perf_counter()
    image = load_rgb(source)
    size = image.size
    result, _ = base_detect(image, threshold=.01)
    tiles = []
    regions = tile_regions(*size) if min(size) >= 2 else []
    inference = float(result["inference_seconds"])
    allocated = [result.get("peak_gpu_allocated_mib")]
    reserved = [result.get("peak_gpu_reserved_mib")]
    for region in regions:
        # PIL crops preserve exactly the same pixels as the D12 PNG crops,
        # but avoid a temporary file for every crop.
        crop = image.crop(region)
        part, _ = base_detect(crop, threshold=.01)
        inference += float(part["inference_seconds"])
        allocated.append(part.get("peak_gpu_allocated_mib"))
        reserved.append(part.get("peak_gpu_reserved_mib"))
        for candidate in part["detections"]:
            mapped = map_tile_detection(candidate, region, size)
            if mapped is not None:
                tiles.append(mapped)
    detections = [
        item for item in merge_tiled(result["detections"], tiles, size)
        if item["confidence"] >= threshold
    ]
    annotated = draw(image, detections)
    elapsed = perf_counter() - start
    def peak(values):
        return max((v for v in values if v is not None), default=None)
    result.update(
        model=result["model"] + " (enhanced tiled)",
        variant="high_tiled",
        confidence_threshold=threshold,
        detection_mode="whole_plus_tiles",
        tile_count=len(regions),
        inference_calls=1 + len(regions),
        inference_seconds=round(inference, 6),
        inference_ms=round(inference * 1000, 3),
        inference_fps=round(1 / inference, 3) if inference > 0 else None,
        total_seconds=round(elapsed, 6),
        total_fps=round(1 / elapsed, 3) if elapsed > 0 else None,
        peak_gpu_allocated_mib=peak(allocated),
        peak_gpu_reserved_mib=peak(reserved),
        detections=detections,
        **summarize(detections),
    )
    return result, annotated


def make_enhanced_detector(device):
    # Lazy imports keep existing paths and tests independent of this option.
    from vision.detection.faster_rcnn_adapter import FasterRCNNDetector
    from vision.detection.ssdlite_adapter import (
        load_rgb_image, draw_detections, summarize_detections, validate_threshold,
    )

    class EnhancedDetector(FasterRCNNDetector):
        def detect(self, source, threshold=.5):
            return enhanced_detect(
                super().detect, source, validate_threshold(threshold),
                load_rgb=load_rgb_image, draw=draw_detections,
                summarize=summarize_detections,
            )

    return EnhancedDetector(device=device, variant="high")
