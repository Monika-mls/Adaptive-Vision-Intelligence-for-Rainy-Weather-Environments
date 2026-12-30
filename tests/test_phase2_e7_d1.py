"""Pure-Python checks for new experiment helpers; no GPU required."""
import unittest
from phase2_checks.audit_severity_e6 import audit_predictions, CLASSES
from phase2_checks.benchmark_detection_d1 import select_scenes
from vision.severity_phase2.fine_tune_e7 import selection_key


def example_predictions():
    rows = []
    for c, sev in enumerate(CLASSES):
        probs = [0.01]*4
        probs[c] = .97
        rows.append({"scene_group_id": "A", "actual_severity": sev,
                     "predicted_severity": sev,
                     **{f"probability_{i}": str(v) for i,v in enumerate(probs)}})
    return rows


class TestAudit(unittest.TestCase):
    def test_perfect(self):
        r = audit_predictions(example_predictions())
        self.assertEqual(r["accuracy"], 1)
        self.assertEqual(r["macro_f1"], 1)
        self.assertEqual(r["strict_all_score_order_scenes"], 1)
        self.assertEqual(r["all_four_correct_scenes"], 1)

    def test_duplicate(self):
        rows = example_predictions()
        with self.assertRaises(ValueError):
            audit_predictions(rows+rows[:1])

    def test_wrong_prediction(self):
        rows = example_predictions()
        rows[0]["predicted_severity"] = "Light"
        with self.assertRaises(ValueError):
            audit_predictions(rows)

    def test_incomplete(self):
        with self.assertRaises(ValueError):
            audit_predictions(example_predictions()[:-1])


class TestDetectionPlan(unittest.TestCase):
    def setUp(self):
        self.rows = [{"split": split, "scene_group_id": scene, "severity": sev}
                     for split, scene in [("validation", "A"), ("validation", "B"),
                                          ("validation", "C"), ("train", "D")]
                     for sev in CLASSES]

    def test_fixed_seed_and_exclusion(self):
        a = select_scenes(self.rows, 2, 42)
        self.assertEqual(a, select_scenes(list(reversed(self.rows)), 2, 42))
        self.assertEqual(len(a), 2)
        self.assertFalse(any(s == "D" for s, _ in a))

    def test_duplicate(self):
        with self.assertRaises(ValueError):
            select_scenes(self.rows+self.rows[:1], 2, 42)

    def test_incomplete(self):
        with self.assertRaises(ValueError):
            select_scenes(self.rows[1:], 2, 42)


class TestSelection(unittest.TestCase):
    def test_accuracy_then_macro_f1(self):
        self.assertGreater(selection_key({"accuracy": .75, "macro_f1": .7}),
                           selection_key({"accuracy": .74, "macro_f1": .8}))
        self.assertGreater(selection_key({"accuracy": .75, "macro_f1": .72}),
                           selection_key({"accuracy": .75, "macro_f1": .7}))


if __name__ == "__main__":
    unittest.main()
