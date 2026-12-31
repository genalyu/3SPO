import unittest
from copy import deepcopy
from .shop_replay import verify, overlap_report
from .test_shop_eval import Session
from .shop_eval import episodes


class Replay(unittest.TestCase):
    def test_transition_integrity(self):
        templates = ("{task_description}", "{action_history}")
        project = lambda texts: (texts, [True]*len(texts))
        generate = lambda prompts: [("click[buy now]", 16, 4) for _ in prompts]
        for row in episodes([Session()], range(3), generate, project, templates):
            verify(row, Session(), project, templates)
            for field in ("action", "obs", "prompt", "page", "answer", "format_valid"):
                bad = deepcopy(row)
                bad["steps"][0][field] = False if field == "format_valid" else "other"
                with self.assertRaises(ValueError):
                    verify(bad, Session(), project, templates)

    def test_repeated_key_and_unordered_shards(self):
        templates = ("{task_description}", "{action_history}")
        rows = list(episodes([Session()], range(3), lambda q: [("go", 10, 4)],
                             lambda texts: (texts, [True]), templates))
        inv = dict(test=["a", "b", "a"], train=["a", "a"], shared_keys=1)
        result = overlap_report(rows[::-1], inv)
        self.assertEqual(result["n"], 3)
        self.assertEqual(result["shared_keys"], 1)
        self.assertEqual(result["shared"]["tasks"], [0, 2])
        self.assertEqual(result["shared"]["metrics"]["success"], .5)
        self.assertEqual(result["unshared"]["metrics"]["score"], .6)
        with self.assertRaises(ValueError):
            overlap_report(rows, dict(inv, shared_keys=2))
        with self.assertRaises(ValueError):
            overlap_report(rows[:-1], inv)
        empty = overlap_report(rows, dict(inv, train=["c"], shared_keys=0))
        self.assertIsNone(empty["shared"]["metrics"])
