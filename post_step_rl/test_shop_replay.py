import unittest
from copy import deepcopy
from .shop_replay import verify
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
