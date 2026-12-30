import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from PIL import Image
from phase2_checks.prepare_nmrd_e15 import (
    CLASSES, checked_path, connected_components, sequential_roles, make_plan, cross_overlap, fingerprint
)


def synthetic_rows():
    return [{"relative_path":f"{folder}/{i:05}.jpg","severity":label,
             "width":"10","height":"10","pixel_sha256":f"{folder}-{i}","dhash128":"0"}
            for folder,label in CLASSES.items() for i in range(100)]


class E15Tests(unittest.TestCase):
    def test_transitive_similarity(self):
        rows=synthetic_rows()[:3]
        p=[{"image_a":rows[0]["relative_path"],"image_b":rows[1]["relative_path"]},
           {"image_a":rows[1]["relative_path"],"image_b":rows[2]["relative_path"]}]
        self.assertEqual(len(connected_components(rows,p)),1)

    def test_roles_and_buffer(self):
        roles=sequential_roles(synthetic_rows())
        self.assertEqual(roles["medium/00069.jpg"],"candidate_train")
        self.assertEqual(roles["medium/00070.jpg"],"boundary_buffer")
        self.assertEqual(roles["medium/00089.jpg"],"boundary_buffer")
        self.assertEqual(roles["medium/00090.jpg"],"reserved_holdout")

    def test_cross_boundary_component_quarantined(self):
        rows=synthetic_rows()
        pairs=[{"image_a":"medium/00001.jpg","image_b":"medium/00099.jpg"}]
        plan={r["relative_path"]:r for r in make_plan(rows,pairs,set())}
        for p in ("medium/00001.jpg","medium/00099.jpg"):
            self.assertEqual(plan[p]["partition"],"quarantine")
            self.assertEqual(plan[p]["reason"],"similarity_group_crosses_sequence_boundary")

    def test_overlap_propagates(self):
        pairs=[{"image_a":"heavy/00001.jpg","image_b":"heavy/00002.jpg"}]
        plan={r["relative_path"]:r for r in make_plan(synthetic_rows(),pairs,{"heavy/00002.jpg"})}
        for p in ("heavy/00001.jpg","heavy/00002.jpg"):
            self.assertEqual(plan[p]["reason"],"possible_realrain_overlap")

    def test_one_representative(self):
        pairs=[{"image_a":"light/00001.jpg","image_b":"light/00002.jpg"}]
        plan={r["relative_path"]:r for r in make_plan(synthetic_rows(),pairs,set())}
        self.assertEqual(plan["light/00001.jpg"]["partition"],"candidate_train")
        self.assertEqual(plan["light/00002.jpg"]["reason"],"additional_similar_frame")

    def test_path_and_overlap(self):
        with TemporaryDirectory() as td:
            root=Path(td)
            p=root/"a.png";Image.new("RGB",(10,10),(5,10,15)).save(p)
            fp=fingerprint(p)
            new={"relative_path":"medium/00001.png","severity":"Medium",**fp}
            old={"image_path":"a.png","split":"validation","severity":"Light",
                 "scene_group_id":"RealRain-1k:1",**fp}
            matches=cross_overlap([new],[old],root)
            self.assertEqual(len(matches),1)
            self.assertTrue(matches[0]["exact_pixel_match"])
            old["split"]="test"
            with self.assertRaises(RuntimeError):cross_overlap([new],[old],root)
            with self.assertRaises(ValueError):checked_path(root,"../secret")
