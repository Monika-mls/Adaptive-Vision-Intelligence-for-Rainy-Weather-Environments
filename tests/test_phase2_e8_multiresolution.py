import unittest
from vision.severity_phase2.multi_resolution_e8 import resize_side, candidate_sizes, key


class TestE8(unittest.TestCase):
    def test_resize_preserves_ratio(self):
        self.assertEqual(resize_side(224),256)
        self.assertEqual(resize_side(320),366)
        self.assertEqual(resize_side(448),512)

    def test_invalid_crop(self):
        with self.assertRaises(ValueError):
            resize_side(1)

    def test_candidates(self):
        self.assertEqual(candidate_sizes(320), {
            "control_224":(224,), "detail":(320,), "fusion":(224,320)})

    def test_invalid_detail(self):
        with self.assertRaises(ValueError):
            candidate_sizes(224)

    def test_tiebreaker(self):
        self.assertGreater(key({"accuracy":.75,"macro_f1":.73}),
                           key({"accuracy":.75,"macro_f1":.72}))


if __name__ == "__main__":
    unittest.main()
