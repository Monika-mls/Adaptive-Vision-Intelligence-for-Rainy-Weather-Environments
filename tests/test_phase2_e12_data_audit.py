from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
import numpy as np
from phase2_checks.audit_severity_data_e12 import (
    CLASSES, eligible_training_groups, group_manifest, residual_metrics, select_review, summarize,
    relative_path, inventory_original, make_review
)


def sample_group():
    return [{"split":"train","scene_group_id":"RealRain-1k:1","label_index":str(i),
             "severity":c,"width":"8","height":"8","image_id":"1",
             "image_path":"clean.png" if i==0 else f"image{i}.png",
             "clean_path":"clean.png" if i!=1 else ""} for i,c in enumerate(CLASSES)]


class AuditTests(unittest.TestCase):
    def test_unique_reference_groups(self):
        r=sample_group()
        groups=group_manifest(r)
        eligible,excluded=eligible_training_groups(groups["train"])
        self.assertEqual(len(eligible),1)
        self.assertFalse(excluded)
        eligible,excluded=eligible_training_groups({"x":r+r[:1]})
        self.assertFalse(eligible)
        self.assertEqual(len(excluded),1)

    def test_no_validation_in_content_audit(self):
        r=sample_group()
        r[0]["split"]="validation"
        with self.assertRaises(ValueError): eligible_training_groups({"x":r})
        with self.assertRaises(ValueError): group_manifest(r)

    def test_residual_units_and_geometry(self):
        clean=np.full((8,8,3),240,dtype=np.uint8)
        rainy=np.full_like(clean,10)
        self.assertEqual(residual_metrics(rainy,clean),{"mae_rgb_8bit":230.0,"patch_mae_rgb_8bit":230.0,
                                                      "changed_pixel_fraction_gt8":1.0})
        with self.assertRaises(ValueError): residual_metrics(rainy[:4],clean)

    def test_summary_and_selection(self):
        records=[]
        for g,values in [("a",[1,2,3]),("b",[3,2,1]),("c",[1,1,5])]:
            for c,v in zip(CLASSES[1:],values):
                records.append({"scene_group_id":g,"severity":c,"mae_rgb_8bit":v,
                                "patch_mae_rgb_8bit":v,"changed_pixel_fraction_gt8":v/5})
        self.assertEqual(summarize(records)["mae_rgb_8bit"]["strict_all_ordered"],1)
        selected=select_review(records,random_n=0,ambiguous_n=2)
        self.assertEqual([g for g,_ in selected],["b","c"])

    def test_safe_path(self):
        with self.assertRaises(ValueError):relative_path(Path("datasets"),"../secret")
        self.assertEqual(relative_path(Path("datasets"),"test/a.png"),Path("datasets/test/a.png"))

    def test_inventory_not_independent(self):
        with TemporaryDirectory() as tmp:
            root=Path(tmp)
            p=root/"original.csv"
            p.write_text("split,scene_group_id,severity,rainy_path,clean_path\ntest,1,Light,l.png,c.png\ntest,1,Heavy,h.png,c.png\n")
            result=inventory_original(root,p,{"RealRain-1k:1"})
            self.assertEqual(result["complete_light_heavy_metadata_pairs"],1)
            self.assertEqual(result["scene_id_overlap_with_finalized_dev"],["RealRain-1k:1"])
            self.assertFalse(result["independent_test_validated"])

    def test_review_sheets(self):
        from PIL import Image
        from phase2_checks.audit_severity_data_e12 import read_csv,audit_training
        with TemporaryDirectory() as tmp:
            root=Path(tmp)
            rows=sample_group()
            for i,r in enumerate(rows):
                Image.new("RGB",(8,8),(i*15,)*3).save(root/r["image_path"])
            groups,_=eligible_training_groups(group_manifest(rows)["train"])
            records=audit_training(root,groups)
            self.assertEqual(len(records),3)
            make_review(root,root,select_review(records),groups)
            self.assertTrue((root/"review_sheets/S001.jpg").is_file())
            self.assertEqual(len(read_csv(root/"review_form.csv")),1)
            self.assertEqual(len(read_csv(root/"review_key_DO_NOT_OPEN_BEFORE_REVIEW.csv")),4)
