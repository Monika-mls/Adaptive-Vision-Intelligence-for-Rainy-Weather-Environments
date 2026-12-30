import unittest
from collections import Counter
from unittest.mock import patch
from vision.severity_phase2.mixed_domain_e16 import (
    class_weights,external_batches,schedule,validate_partition_metadata,NMRD_COUNTS,HOLDOUT_COUNTS
)


class E16Tests(unittest.TestCase):
    def test_balanced_weights(self):
        labels=[0]*482+[1]*162+[2]*130+[3]*132
        weights=class_weights(labels)
        for c,n in Counter(labels).items():
            self.assertAlmostEqual(n*weights[c],906/4)
        self.assertAlmostEqual(sum(weights[x] for x in labels)/len(labels),1.)
        with self.assertRaises(ValueError):class_weights([0,1,2])

    def test_every_nmrd_image_once(self):
        b=external_batches(906,32,43)
        self.assertEqual(sorted(x for batch in b for x in batch),list(range(906)))
        self.assertEqual(b,external_batches(906,32,43))
        self.assertNotEqual(b,external_batches(906,32,44))

    def test_schedule_preserves_domains_and_rows(self):
        original=[[1,2],[3,4]];nmrd=[[8,9],[2]]
        jobs=schedule(original,nmrd,42)
        self.assertEqual(sorted(x for role,ids in jobs if role=="realrain" for x in ids),[1,2,3,4])
        self.assertEqual(sorted(x for role,ids in jobs if role=="nmrd" for x in ids),[2,8,9])
        self.assertEqual(jobs,schedule(original,nmrd,42))

    def test_partition_disjointness(self):
        folders={"No Rain":"no_rain","Light":"light","Medium":"medium","Heavy":"heavy"}
        def rows(count,role,start):
            return [{"relative_path":f"{folders[c]}/{i+start}.jpg","severity":c,
                     "partition":role,"candidate_group_id":f"{c}-{i+start}","pixel_sha256":f"{c}-{i+start}"}
                    for c,n in count.items() for i in range(n)]
        t=rows(NMRD_COUNTS,"candidate_train",0);h=rows(HOLDOUT_COUNTS,"reserved_holdout",1000)
        q=[{"relative_path":f"quarantine/{i}","partition":"quarantine"} for i in range(245)]
        validate_partition_metadata(t,h,t+h+q)
        h[0]["candidate_group_id"]=t[0]["candidate_group_id"]
        with self.assertRaises(RuntimeError):validate_partition_metadata(t,h,t+h+q)

    def test_missing_training_class_rejected(self):
        with self.assertRaises(RuntimeError):validate_partition_metadata([],[],[])
