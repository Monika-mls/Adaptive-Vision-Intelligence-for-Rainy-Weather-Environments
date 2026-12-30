import unittest
from vision.severity_phase2 import local_ordinal_e9 as e


def rows():
    return [{"group":g,"label":y}
            for g,labels in (("a",[0,1,2,3]),("b",[0,1,3]),("c",[0,1,2,3,3]),("d",[0,1,2,3]))
            for y in labels]


class E9Tests(unittest.TestCase):
    def test_patch_geometry(self):
        boxes=e.patch_boxes(1920,1080)
        self.assertEqual(len(set(boxes)),4)
        for x,y,r,b in boxes:
            self.assertTrue(0<=x<r<=1920 and 0<=y<b<=1080)
            self.assertEqual((r-x,b-y),(224,224))

    def test_small_sources(self):
        for x,y,r,b in e.patch_boxes(100,300):
            self.assertTrue(0<=x<r<=100 and 0<=y<b<=300)
            self.assertEqual((r-x,b-y),(100,100))
        with self.assertRaises(ValueError):e.patch_boxes(0,300)

    def test_complete_groups(self):
        self.assertEqual(e.complete_groups(rows()),{"a","d"})

    def test_batches_preserve_group_and_row_coverage(self):
        r=rows()
        a=list(e.scene_batches(r,8,42))
        self.assertEqual(a,list(e.scene_batches(r,8,42)))
        self.assertEqual(sorted(i for b in a for i in b),list(range(len(r))))
        self.assertTrue(all(len(b)<=8 for b in a))
        for ids in e.group_indices(r).values():
            self.assertTrue(any(set(ids).issubset(b) for b in a))

    def test_pairs_only_complete_training_groups(self):
        r=rows();pairs=[]
        for ids in e.scene_batches(r,8,42):
            for i,j,distance in e.ranking_pairs(r,ids,e.complete_groups(r)):
                a,b=r[ids[i]],r[ids[j]]
                self.assertEqual(a["group"],b["group"])
                self.assertEqual(b["label"]-a["label"],distance)
                pairs.append((a["group"],a["label"],b["label"]))
        self.assertEqual(len(set(pairs)),12)
        self.assertEqual(len(pairs),12)

    def test_refuse_partial_rank_group(self):
        with self.assertRaises(RuntimeError):e.ranking_pairs(rows(),[0,1],{"a"})

    def test_metric_key(self):
        self.assertGreater(e.metric_key({"accuracy":.66,"macro_f1":.6}),e.metric_key({"accuracy":.64,"macro_f1":.65}))


if __name__=="__main__":unittest.main()
