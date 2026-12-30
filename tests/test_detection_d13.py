from collections import Counter
from PIL import Image
from vision.detection.enhanced_detection import enhanced_detect
from phase2_checks.install_detection_d13 import patch_pipeline, patch_backend, patch_frontend


def test_enhanced_detector():
    calls = []
    def fake(image, threshold):
        calls.append((image.size, threshold))
        # Include non-traffic COCO class and a whole-frame detection.
        detections = [{"class_name": "umbrella", "class_id": 28,
                       "bbox": [10, 10, 30, 30], "confidence": .8}]
        return {"model":"Faster R-CNN", "detections":detections,
                "inference_seconds":.1,
                "peak_gpu_allocated_mib":100,
                "peak_gpu_reserved_mib":200}, image.copy()
    def summary(ds):
        return {"total_objects":len(ds), "class_counts":dict(Counter(d["class_name"] for d in ds))}
    result, annotation = enhanced_detect(
        fake, Image.new("RGB", (100,100)), .5,
        load_rgb=lambda x:x.copy(), draw=lambda img,ds:img.copy(), summarize=summary)
    assert result["variant"] == "high_tiled"
    assert len(calls)==5 and all(t==.01 for _,t in calls)
    assert result["tile_count"]==4
    assert result["inference_seconds"]==.5
    assert result["peak_gpu_allocated_mib"]==100
    assert result["total_objects"]==4  # one duplicate suppressed
    assert result["class_counts"]=={"umbrella":4}
    assert annotation.size==(100,100)
    assert all(d["confidence"]<=.8 for d in result["detections"])


def test_install_patches():
    pipeline = "def make_detector(variant, device):\n    return None\n\nif detector_variant not in ('high','320','ssdlite'):\n    pass\n"
    backend = "if variant not in ('high','320','ssdlite'):\n    pass\nhealth(detector_variants=['high','320','ssdlite'])"
    frontend = '<option value="high">Faster R-CNN high</option>'
    for patch, source in [(patch_pipeline,pipeline),(patch_backend,backend),(patch_frontend,frontend)]:
        changed=patch(source)
        assert "high_tiled" in changed
        assert patch(changed)==changed
