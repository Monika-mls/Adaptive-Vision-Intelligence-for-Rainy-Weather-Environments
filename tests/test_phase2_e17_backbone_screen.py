from collections import Counter
import unittest
from vision.severity_phase2.backbone_screen_e17 import grouped_folds, advancement


def rows():
    return [{"group": f"scene-{g}", "label": k, "pixel_hash": f"{g}-{k}"}
            for g in range(12) for k in range(4)]


def metrics(acc, f1, heavy, bypass):
    return {"accuracy": acc, "macro_f1": f1, "per_class": {"Heavy":{"recall":heavy}},
            "rainy_predicted_no_rain": bypass}


class TestE17(unittest.TestCase):
    def test_cover_balanced_deterministic(self):
        r = rows()
        folds = grouped_folds(r)
        self.assertEqual(folds, grouped_folds(r))
        self.assertEqual(sorted(i for f in folds for i in f), list(range(len(r))))
        self.assertTrue(all(Counter(r[i]["label"] for i in f) == {k:4 for k in range(4)} for f in folds))

    def test_exact_duplicate_components_link_transitively(self):
        r = rows()
        r[4]["pixel_hash"] = r[0]["pixel_hash"]
        r[8]["pixel_hash"] = r[5]["pixel_hash"]
        fs = grouped_folds(r)
        self.assertTrue(any({0,4,8}.issubset(f) for f in map(set,fs)))
        self.assertEqual(sorted(i for f in fs for i in f), list(range(len(r))))

    def test_missing_class_rejected(self):
        r = [x for x in rows() if x["label"] != 3]
        with self.assertRaisesRegex(RuntimeError, "class"):
            grouped_folds(r)

    def test_too_few_groups_rejected(self):
        with self.assertRaisesRegex(ValueError, "Too few"):
            grouped_folds(rows()[:4])

    def test_advancement(self):
        cases = [
            (metrics(.72,.70,.65,8),True),
            (metrics(.71,.70,.65,8),False),
            (metrics(.73,.695,.65,8),True),
            (metrics(.73,.69,.65,8),True),
            (metrics(.73,.68,.65,8),False),
            (metrics(.73,.70,.59,8),False),
            (metrics(.73,.70,.65,11),False),
        ]
        for large, expected in cases:
            with self.subTest(large=large):
                self.assertEqual(advancement(metrics(.70,.68,.60,10),large)["advance_large_to_full_fit"], expected)


if __name__ == "__main__":
    unittest.main()
