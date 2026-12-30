import unittest
from phase2_checks.calibrate_severity_e20 import complete, choose_anchors, fresh_sample, advancement
from vision.severity_phase2.local_ordinal_e9 import CLASSES

def rows():
    return [{"group":f"g{g}","label":c,"pixel_hash":f"{g}-{c}","path":f"{g}-{c}.png"} for g in range(100) for c in range(4)]

class TestE20(unittest.TestCase):
    def test_anchor_bands_and_exclusions(self):
        groups=complete(rows())
        residuals={g:float(g[1:]) for g in groups}
        a=choose_anchors(groups,residuals,{"g0"},{"1-0"})
        self.assertEqual(a,choose_anchors(groups,residuals,{"g0"},{"1-0"}))
        self.assertEqual(len(set(a)),4)
        self.assertNotIn("g0",a);self.assertNotIn("g1",a)
        self.assertEqual([int(g[1:])//25 for g in a],[0,1,2,3])
    def test_fresh_sample_disjoint(self):
        r=rows(); old=r[0:4]; anchors=r[4:20]
        selected=fresh_sample(r,old,anchors)
        self.assertEqual(len(selected),48)
        self.assertEqual(len({x["group"] for x in selected}),48)
        self.assertFalse({x["group"] for x in selected}&{x["group"] for x in old+anchors})
        self.assertFalse({x["pixel_hash"] for x in selected}&{x["pixel_hash"] for x in old+anchors})
    def test_incomplete_groups(self):
        self.assertNotIn("g0",complete(rows()[1:]))
    def test_decision(self):
        key=[{"review_id":f"{c}-{i}","source_label":c} for c in CLASSES for i in range(12)]
        a={r["review_id"]:r["source_label"] for r in key}
        b=dict(a)
        self.assertTrue(advancement(key,a,b)["recommend_larger_training_label_review"])
        for i in range(7):
            b[f"Medium-{i}"]="Light"
        self.assertFalse(advancement(key,a,b)["recommend_larger_training_label_review"])
    def test_uncertain_not_counted_as_certain_agreement(self):
        key=[{"review_id":f"{c}-{i}","source_label":c} for c in CLASSES for i in range(12)]
        a={r["review_id"]:"Uncertain" for r in key}
        report=advancement(key,a,a)
        self.assertEqual(report["rainy_both_certain_agreement"],0)
        self.assertFalse(report["recommend_larger_training_label_review"])

if __name__=="__main__":unittest.main()
