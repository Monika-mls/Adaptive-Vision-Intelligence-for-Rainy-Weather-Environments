import tempfile
import unittest
from pathlib import Path
from PIL import Image

from vision.detection import multiscale as m
from phase2_checks.aau_detection_d12 import development_gate, evaluate_all


def det(label, box, score=.8):
    return {"class_name":label,"bbox":box,"confidence":score}


class TestMultiscale(unittest.TestCase):
    def test_four_crops_cover_image_with_overlap(self):
        self.assertEqual(m.tile_regions(640,480),
            [(0,0,400,300),(240,0,640,300),(0,180,400,480),(240,180,640,480)])
        self.assertEqual(m.tile_regions(2,2),[])

    def test_tile_coordinate_mapping(self):
        q=m.map_tile_detection(det("bicycle",[20,30,80,100]),(240,180,640,480),(640,480))
        self.assertEqual(q["bbox"],[260,210,320,280])
        self.assertAlmostEqual(q["confidence"],.72)
        self.assertEqual(q["native_confidence"],.8)

    def test_internal_edge_rejected_real_edge_retained(self):
        self.assertIsNone(m.map_tile_detection(det("car",[0,50,40,90]),(240,0,640,300),(640,480)))
        self.assertIsNotNone(m.map_tile_detection(det("car",[0,50,40,90]),(0,0,400,300),(640,480)))

    def test_low_confidence_tile_rejected(self):
        self.assertIsNone(m.map_tile_detection(det("person",[20,20,50,50],.05),(0,0,400,300),(640,480)))

    def test_nms_preserves_classes(self):
        preds=[det("person",[10,10,50,80],.8),det("person",[10,10,50,80],.9),
               det("bicycle",[10,10,50,80],.7)]
        q=m.nms(preds,(640,480))
        self.assertEqual(len(q),2)
        self.assertEqual(q[0]["confidence"],.9)
        self.assertEqual(q[1]["class_name"],"bicycle")

    def test_combination_retains_missing_detections(self):
        raw=[det("car",[10,10,50,50],.91),det("bicycle",[150,40,190,90],.74)]
        after=[det("car",[10,10,50,50],.93)]
        q=m.combine_views(raw,after,(640,480))
        self.assertEqual([x["class_name"] for x in q],["car","bicycle"])
        self.assertEqual(q[0]["evidence_view"],"restored")
        self.assertEqual(q[1]["evidence_view"],"original")
        self.assertEqual(q[1]["confidence"],.74)
        self.assertNotIn("evidence_view",raw[0])

    def test_bypass_does_not_remerge(self):
        raw=[det("car",[10,10,50,50]),det("car",[10,10,50,50])]
        self.assertEqual(len(m.combine_views(raw,raw,(640,480),identical=True)),2)

    def test_tile_candidates_add_nonoverlapping_object(self):
        full=[det("car",[0,0,40,40],.9)]
        tile=[det("car",[0,0,40,40],.6),det("bicycle",[200,200,250,270],.7)]
        q=m.merge_tiled(full,tile,(640,480))
        self.assertEqual(len(q),2)
        self.assertEqual(q[0]["source"],"whole")

    def test_collect_tiles_uses_sequential_lossless_files(self):
        calls=[]
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp)/"source.png"
            Image.new("RGB",(640,480),color="black").save(p)
            def fake(path,size):
                with Image.open(path) as im: self.assertEqual(im.size,size)
                calls.append(path)
                return [det("car",[20,30,60,100],.8)],10.,20.
            proposals,stats=m.collect_tiles(p,fake)
        self.assertEqual(len(proposals),4)
        self.assertEqual(len(calls),4)
        self.assertEqual(stats["tile_calls"],4)
        self.assertEqual(stats["tile_inference_ms"],40.)
        self.assertEqual(stats["peak_gpu_allocated_mib"],20.)
        self.assertTrue(all(not p.exists() for p in calls))

    def test_development_gate_checks_both_metrics(self):
        candidate={"mask_aware":{"map50":.02,"f1":.01},"strict_all_boxes":{"map50":.01,"f1":.01}}
        self.assertTrue(development_gate(candidate))
        candidate["strict_all_boxes"]["f1"]=-.01
        self.assertFalse(development_gate(candidate))

    def test_compare_includes_each_view(self):
        import numpy as np
        item={"id":1,"width":100,"height":100,"ignore_integral":np.zeros((101,101),dtype=int),
              "boxes":[{"id":1,"class_name":"car","bbox":[0,0,10,10],"ignore":False}]}
        p={1:[det("car",[0,0,10,10])]}
        predictions={n:p for n in ("original","restored","tiled_original","tiled_restored","combined_whole","combined_tiled")}
        scores,deltas,gates=evaluate_all([item],predictions)
        self.assertEqual(len(scores),6)
        self.assertEqual(deltas["tiled_original_vs_original"]["mask_aware"]["map50"],0.)
        self.assertFalse(any(gates.values()))


if __name__=="__main__": unittest.main()
