import unittest
from phase2_checks.bdd_detection_d2 import (iou,clip_box,choose,ranked_matches,ap101,score,MAP)


def box(c="car",coords=(0,0,100,100),ignore=False):
    return {"class_name":c,"bbox":list(coords),"ignore":ignore}


def pred(c="car",coords=(0,0,100,100),confidence=.9):
    return {"class_name":c,"bbox":list(coords),"confidence":confidence}


class TestD2(unittest.TestCase):
    def test_iou(self):
        self.assertAlmostEqual(iou([0,0,100,100],[50,0,150,100]),1/3)
        self.assertEqual(iou([0,0,10,10],[20,20,30,30]),0)

    def test_clipping(self):
        self.assertEqual(clip_box([-2,-4,105,120],100,100),[0,0,100,100])
        with self.assertRaises(ValueError):
            clip_box([20,20,10,10],100,100)

    def test_perfect(self):
        items=[{"name":"A","boxes":[box()]}]
        summary=score(items,{"A":[pred()]})
        self.assertEqual(summary["map50_retained"],1.)
        self.assertEqual(summary["threshold_sweep"]["0.5"]["f1"],1.)

    def test_duplicate_is_false_positive(self):
        items=[{"name":"A","boxes":[box()]}]
        n,m=ranked_matches(items,{"A":[pred(),pred(confidence=.8)]},"car")
        self.assertEqual(n,1)
        self.assertEqual(m,[(.9,1,0),(.8,0,1)])
        self.assertAlmostEqual(score(items,{"A":[pred(),pred(confidence=.8)]})["threshold_sweep"]["0.5"]["precision"],.5)

    def test_false_positive_before_true_positive(self):
        items=[{"name":"A","boxes":[box()]}]
        n,m=ranked_matches(items,{"A":[pred(coords=(200,200,300,300)),pred(confidence=.8)]},"car")
        self.assertEqual(ap101(n,m),.5)

    def test_missed_object(self):
        summary=score([{"name":"A","boxes":[box()]}],{"A":[]})
        self.assertEqual(summary["map50_retained"],0.)
        self.assertEqual(summary["threshold_sweep"]["0.5"]["fn"],1)

    def test_empty_class_and_crowd(self):
        n,m=ranked_matches([{"name":"A","boxes":[box(ignore=True)]}],{"A":[pred()]},"car")
        self.assertEqual(n,0)
        self.assertEqual(m,[])
        self.assertIsNone(ap101(n,m))

    def test_weather_sampling(self):
        rows=[{"name":str(i),"attributes":{"weather":w},"labels":[]}
              for i,w in enumerate(["rainy"]*4+["clear"]*3+["snowy"])]
        a,_=choose(rows,2,1,42)
        b,_=choose(list(reversed(rows)),2,1,42)
        self.assertEqual(a,b)
        self.assertEqual([w for w,_ in a],["rainy","rainy","clear"])

    def test_missing_weather(self):
        with self.assertRaises(ValueError):
            choose([{"name":"a","labels":[]}],1,1,42)

    def test_class_mapping(self):
        self.assertEqual(MAP["pedestrian"],"person")
        self.assertNotIn("traffic sign",MAP)


if __name__=="__main__":
    unittest.main()
