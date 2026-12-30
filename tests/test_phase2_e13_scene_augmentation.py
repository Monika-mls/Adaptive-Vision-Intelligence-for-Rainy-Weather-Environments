import unittest
from vision.severity_phase2.scene_augmentation_e13 import view_plan,shifted_boxes


class AugmentationTests(unittest.TestCase):
    def test_same_scene_seed_is_stable(self):
        self.assertEqual(view_plan("RealRain-1k:1",1),view_plan("RealRain-1k:1",1))
        self.assertNotEqual(view_plan("RealRain-1k:1",1),view_plan("RealRain-1k:2",1))

    def test_variants_are_distinct(self):
        a,b=view_plan("scene",1),view_plan("scene",2)
        self.assertTrue(a[0]);self.assertFalse(b[0])
        self.assertNotEqual(a[1],b[1])
        with self.assertRaises(ValueError):view_plan("scene",0)

    def test_jitter_bounds(self):
        for variant in (1,2):
            _,centers=view_plan("scene",variant)
            for (x,y),(cx,cy) in zip(centers,[(.25,.25),(.75,.25),(.25,.75),(.75,.75)]):
                self.assertLessEqual(abs(x-cx),.12+1e-12)
                self.assertLessEqual(abs(y-cy),.12+1e-12)

    def test_native_crops(self):
        _,c=view_plan("scene",1)
        boxes=shifted_boxes(1920,1080,c)
        self.assertEqual(len(boxes),4)
        for x,y,r,b in boxes:
            self.assertEqual((r-x,b-y),(224,224))
            self.assertTrue(0<=x<r<=1920 and 0<=y<b<=1080)

    def test_small_images_and_bad_geometry(self):
        _,c=view_plan("scene",2)
        for x,y,r,b in shifted_boxes(100,150,c):
            self.assertEqual((r-x,b-y),(100,100))
            self.assertTrue(0<=x<r<=100 and 0<=y<b<=150)
        with self.assertRaises(ValueError):shifted_boxes(0,150,c)
        with self.assertRaises(ValueError):shifted_boxes(200,200,[(-.1,.1)]*4)
