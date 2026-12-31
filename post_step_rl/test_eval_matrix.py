import unittest
from .eval_matrix import plan


class TestPlan(unittest.TestCase):
    def test_coverage(self):
        jobs = plan(["a", "b"], [42, 43, 44], 4)
        self.assertEqual(len(set(jobs)), 24)
        for model in ["a", "b"]:
            for seed in [42,43,44]:
                for split, size in [("valid_seen",140), ("valid_unseen",134)]:
                    tasks = [i for _, m, s, t, r, w in jobs if (m,s,t)==(model,seed,split)
                             for i in range(r,size,w)]
                    self.assertEqual(sorted(tasks), list(range(size)))
        for seeds, devices in [([42,42],4), ([42],3), ([42],0)]:
            with self.assertRaises(ValueError):
                plan(["a","b"], seeds, devices)
