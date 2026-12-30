import tempfile
from pathlib import Path
import unittest
from phase2_checks.review_severity_e19 import sample_stratified, summarize, parse_reviewer,write_csv,FIELDS

class TestE19(unittest.TestCase):
    def test_sampling_unique_balanced(self):
        rows=[{"label":c,"group":str(g),"pixel_hash":f"{c}-{g}","path":f"{c}-{g}.png"}
              for c in range(4) for g in range(24)]
        out=sample_stratified({"RealRain":rows},n=4)
        self.assertEqual(out,sample_stratified({"RealRain":rows},n=4))
        self.assertEqual(len(out),16)
        self.assertEqual(len({r["group"] for r in out}),16)
        self.assertEqual(len({r["pixel_hash"] for r in out}),16)
        self.assertEqual([sum(r["label"]==c for r in out) for c in range(4)],[4]*4)
    def test_insufficient_groups(self):
        rows=[{"label":c,"group":"same","pixel_hash":str(c),"path":str(c)} for c in range(4)]
        with self.assertRaises(RuntimeError):sample_stratified({"RealRain":rows},n=1)
    def test_summary(self):
        key=[{"review_id":str(i),"source_label":"Heavy"} for i in range(4)]
        a={"0":"Heavy","1":"Medium","2":"Uncertain","3":"Light"}
        b={"0":"Heavy","1":"Medium","2":"Heavy","3":"Heavy"}
        m=summarize(key,a,b)
        self.assertEqual(m["counts"]["both_agree_source"],1)
        self.assertEqual(m["counts"]["both_agree_different_label"],1)
        self.assertEqual(m["counts"]["at_least_one_uncertain"],1)
        self.assertEqual(m["counts"]["reviewers_disagree_both_certain"],1)
        self.assertEqual(m["proportions"]["reviewer_agreement_all"],.5)
    def test_review_validation(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/"r.csv"
            row={"pack_id":"abc","review_id":"R001","reviewer_code":"A","visual_label":"Light"}
            write_csv(p,[row],FIELDS)
            self.assertEqual(parse_reviewer(p,"abc",{"R001"},"A"),{"R001":"Light"})
            with self.assertRaises(ValueError):parse_reviewer(p,"other",{"R001"},"A")
            with self.assertRaises(ValueError):parse_reviewer(p,"abc",{"R001","R002"},"A")
            with self.assertRaises(ValueError):parse_reviewer(p,"abc",{"R001"},"B")
    def test_no_duplicated_pixels_across_sources(self):
        a=[{"label":c,"group":str(g),"pixel_hash":f"{c}-{g}","path":f"{c}-{g}"} for c in range(4) for g in range(24)]
        b=[dict(r) for r in a]
        out=sample_stratified({"A":a,"B":b},n=2)
        self.assertEqual(len({r["pixel_hash"] for r in out}),16)

if __name__=="__main__":unittest.main()
