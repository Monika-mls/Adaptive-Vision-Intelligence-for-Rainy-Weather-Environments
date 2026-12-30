from pathlib import Path
import tempfile
import unittest
from vision.severity_phase2.ensemble_e18 import average_probabilities, decision, verify_e17

class TestE18(unittest.TestCase):
    def test_fixed_average_not_logits(self):
        self.assertEqual(average_probabilities([.5,.25,.125,.125],[.25,.5,.125,.125]),
                         [.375,.375,.125,.125])
    def test_bad_probs(self):
        for a in ([1,0,0], [1,1,0,0], [1.1,-.1,0,0], [float("nan"),0,0,1]):
            with self.subTest(a=a), self.assertRaises(ValueError):
                average_probabilities(a,[1,0,0,0])
    def test_symmetry(self):
        a=[1,0,0,0]; b=[0,0,0,1]
        self.assertEqual(average_probabilities(a,b),average_probabilities(b,a))
    def test_decision(self):
        def m(correct,f1,heavy,bypass):
            return {"correct_predictions":correct,"macro_f1":f1,
                    "confusion_matrix":[[0]*4]*3+[[0,0,0,heavy]],"rainy_predicted_no_rain":bypass}
        for args,expected in [((316,.71,65,8),True),((315,.71,65,8),False),
            ((330,.69,65,8),False),((330,.71,64,8),False),((330,.71,65,9),False)]:
            with self.subTest(args=args):
                self.assertEqual(decision(m(*args))["recommend_separate_further_evaluation"],expected)
        self.assertTrue(decision(m(330,.71,65,8))["target_75_percent_on_development_validation"])
        self.assertFalse(decision(m(329,.71,65,8))["target_75_percent_on_development_validation"])
    def test_wrong_e17_artifact_rejected(self):
        with tempfile.TemporaryDirectory() as td:
            p=Path(td); (p/"summary.json").write_text("{}")
            with self.assertRaisesRegex(RuntimeError,"artifact hash"):
                verify_e17(p)
if __name__=="__main__":unittest.main()
