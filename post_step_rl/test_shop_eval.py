import unittest
from .shop_eval import episodes, summarize, prompt


class Session:
    def reset(self, index):
        self.env = self
        self.index = index
        self.n = 0
        return f"Shop [SEP] Instruction: [SEP] task{index} [SEP] Search"

    def get_available_actions(self):
        return dict(has_search_bar=True, clickables=["Buy Now"])

    def step(self, action):
        self.n += 1
        value = [1., .6, 0.][self.index] if self.n == self.index+1 else 0.
        return "next", int(value==1), bool(value or self.n==30), dict(terminal=bool(value), task_score=value)


class ShopEvaluation(unittest.TestCase):
    def test_variable_episodes(self):
        def generate(q):
            return [("ANSWER", 4096, 512) for _ in q]
        def project(text):
            text[:] = ["click[buy now]"] * len(text)
            return text, [1]*len(text)
        rows = list(episodes([Session(), Session()], range(3), generate, project,
                             ("{task_description} {current_observation}", "{action_history}")))
        report = summarize(rows, range(3))
        self.assertEqual(report["wins"], 1)
        self.assertAlmostEqual(report["score"], 1.6/3)
        self.assertEqual(report["steps"], 33)
        self.assertEqual(rows[0]["steps"][0]["answer"], "ANSWER")
        self.assertIn("Observation 28", rows[-1]["steps"][-1]["prompt"])
        self.assertNotIn("Observation 27", rows[-1]["steps"][-1]["prompt"])
        for bad in (rows[:-1], rows+rows[:1], [dict(rows[0], success=0)]+rows[1:]):
            with self.assertRaises(ValueError):
                summarize(bad, range(3))
