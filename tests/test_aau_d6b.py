import io
import unittest
from PIL import Image
from phase2_checks.audit_aau_d6b import filter_annotations, compute_dhash, duplicate_candidates, load_mask, safe_relative

class TestAAUD6B(unittest.TestCase):
    def test_placeholder_filter(self):
        base={"id":1,"image_id":1,"category_id":1,"bbox":[2,2,5,7],"area":20,"iscrowd":0,"segmentation":[[2,2,7,2,7,9]]}
        data={"images":[{"id":1,"width":20,"height":20,"split":"train"}],"categories":[{"id":1,"name":"car"}],
              "annotations":[base,{**base,"id":2,"bbox":[1000,1000,-1000,-1000],"area":0,"segmentation":[]}]}
        clean,removed,counts,_=filter_annotations(data)
        self.assertEqual(removed,[2])
        self.assertEqual(len(clean["annotations"]),1)
        self.assertEqual(counts["train"]["car"],1)

    def test_unexpected_bad_box(self):
        data={"images":[{"id":1,"width":20,"height":20,"split":"train"}],"categories":[{"id":1,"name":"car"}],
              "annotations":[{"id":1,"image_id":1,"category_id":1,"bbox":[2,2,-1,1],"area":1,"iscrowd":0,"segmentation":[]}]}
        with self.assertRaises(ValueError):
            filter_annotations(data)

    def test_mask_and_hash(self):
        im=Image.new("L",(16,16),255)
        b=io.BytesIO()
        im.save(b,format="PNG")
        self.assertEqual(load_mask(b.getvalue(),(16,16)).max(),255)
        self.assertEqual(compute_dhash(im),0)
        with self.assertRaises(ValueError):
            load_mask(b.getvalue(),(17,16))

    def test_duplicate_candidates(self):
        rows=[{"path":"one","split":"train","dhash":0},{"path":"two","split":"validation","dhash":3},
              {"path":"three","split":"train","dhash":2**64-1}]
        self.assertEqual(len(duplicate_candidates(rows)),1)

    def test_safe_path(self):
        self.assertEqual(str(safe_relative("a/b.png")).replace("\\","/"),"a/b.png")
        with self.assertRaises(ValueError):
            safe_relative("../x")

if __name__ == "__main__":
    unittest.main()
