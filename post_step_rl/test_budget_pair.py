import unittest
from .budget_pair import compare


class Budgets(unittest.TestCase):
    def test_matching(self):
        seeds = [42,43,44]
        a = [dict(protocol=dict(seed=s, model="m"), tasks=["x","y"], simulator_steps=100,
                  policy_tokens=500, updates=0, candidates=10) for s in seeds]
        b = [dict(r, tasks=["x"], simulator_steps=105) for r in reversed(a)]
        result = compare(a,b,seeds)
        self.assertEqual(result["episode_counts"], [[2,1]]*3)
        self.assertEqual(result["budgets"]["simulator_steps"]["relative_to_immediate_pct"],5.)
        self.assertIsNone(result["budgets"]["updates"]["relative_to_immediate_pct"])
        for bad in (dict(tasks=["y"]),dict(policy_tokens=-1),
                    dict(protocol=dict(seed=44, model="other"))):
            with self.assertRaises(ValueError):
                compare(a,[dict(b[0],**bad)]+b[1:],seeds)
