import csv
import hashlib
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch
from PIL import Image
from phase2_checks.audit_external_severity_e14 import discover,fingerprint,duplicate_candidates,manifest_index,run


class E14Tests(unittest.TestCase):
    def test_class_discovery(self):
        with TemporaryDirectory() as tmp:
            root=Path(tmp); (root/"medium").mkdir()
            Image.new("RGB",(16,8)).save(root/"medium"/"a.JPG")
            (root/"medium"/"notes.txt").write_text("not an image")
            rows,missing=discover(root)
            self.assertEqual(len(rows),1)
            self.assertEqual(rows[0][1],"Medium")
            self.assertIn("heavy",missing)

    def test_exact_hash_compatible(self):
        with TemporaryDirectory() as tmp:
            p=Path(tmp)/"a.png"; im=Image.new("RGB",(10,12),(3,2,1)); im.save(p)
            r=fingerprint(p)
            self.assertEqual(r["pixel_sha256"],hashlib.sha256(b"RGB:10:12:"+im.tobytes()).hexdigest())
            self.assertEqual(len(r["dhash128"]),32)

    def test_duplicate_conflict_and_near_match(self):
        rows=[{"relative_path":"a","severity":"Light","pixel_sha256":"x","dhash128":"0"},
              {"relative_path":"b","severity":"Heavy","pixel_sha256":"x","dhash128":"0"},
              {"relative_path":"c","severity":"Heavy","pixel_sha256":"z","dhash128":"1"},
              {"relative_path":"d","severity":"Medium","pixel_sha256":"w","dhash128":"ffffffffffffffffffffffffffffffff"}]
        pairs=duplicate_candidates(rows)
        self.assertEqual(len(pairs),3)
        self.assertTrue(pairs[0]["exact_pixel_match"])
        self.assertTrue(pairs[0]["different_labels"])
        self.assertTrue(any(not r["exact_pixel_match"] for r in pairs))

    def test_incomplete_data_and_exact_overlap(self):
        with TemporaryDirectory() as tmp:
            root=Path(tmp); ds=root/"nmrd"; (ds/"light").mkdir(parents=True)
            p=ds/"light"/"a.png"; Image.new("RGB",(12,12),(1,2,3)).save(p)
            (ds/"light"/"broken.jpg").write_text("invalid")
            h=fingerprint(p)["pixel_sha256"]
            manifest=root/"manifest.csv"
            manifest.write_text("pixel_sha256,split,severity,scene_group_id,image_path\n"
                                +h+",validation,Light,RealRain-1k:1,a.png\n")
            digest=hashlib.sha256(manifest.read_bytes()).hexdigest()
            with patch("phase2_checks.audit_external_severity_e14.MANIFEST_SHA",digest):
                report=run(ds,manifest,root/"out")
            self.assertEqual(report["status"],"incomplete_data")
            self.assertEqual(report["decoded_total"],1)
            self.assertEqual(report["unreadable_images"],1)
            self.assertEqual(report["exact_matches_finalized_realrain"],1)
            self.assertFalse(report["splits_created"])
            self.assertFalse(report["independent_test_validated"])

    def test_manifest_hash_guard(self):
        with TemporaryDirectory() as tmp:
            p=Path(tmp)/"wrong.csv";p.write_text("wrong")
            with self.assertRaises(RuntimeError):manifest_index(p)
