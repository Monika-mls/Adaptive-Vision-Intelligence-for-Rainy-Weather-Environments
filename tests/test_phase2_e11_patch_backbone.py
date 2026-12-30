import unittest
from vision.severity_phase2 import patch_backbone_e11 as e


class E11Tests(unittest.TestCase):
    def test_block_partition(self):
        early,late=e.block_indices(13)
        self.assertEqual(early,list(range(9)))
        self.assertEqual(late,[9,10,11,12])
        self.assertTrue(set(early).isdisjoint(late))
        self.assertEqual(early+late,list(range(13)))

    def test_wrong_architecture(self):
        with self.assertRaisesRegex(RuntimeError,"13"):e.block_indices(12)

    def test_activation_memory_estimate(self):
        self.assertEqual(e.cache_bytes(3100,(48,20,20),(4,48,14,14)),
                         3100*(48*20*20+4*48*14*14)*4)

    def test_metrics_locked_to_E9(self):
        self.assertEqual(sum(e.e10.E9_MATRIX[i][i] for i in range(4)),307)
        self.assertEqual(sum(map(sum,e.e10.E9_MATRIX)),440)

    def test_scene_pack_preserves_pairs(self):
        rows=[{"group":g,"label":i} for g in ("a","b","c") for i in range(4)]
        groups=e.e9.complete_groups(rows)
        batches=list(e.e9.scene_batches(rows,8,43))
        self.assertEqual(sum(len(e.e9.ranking_pairs(rows,b,groups)) for b in batches),18)
        self.assertEqual(sorted(i for b in batches for i in b),list(range(12)))


if __name__=="__main__":unittest.main()
