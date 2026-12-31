import unittest
from .probe import questions, summarize


class TestProbe(unittest.TestCase):
    def test_controls(self):
        a, b, c = questions("task")
        self.assertEqual(a, ("task", True))
        self.assertEqual(c, ("task", False))
        self.assertTrue(b[0].startswith("task") and b[1])
        rows = [dict(action=None, text="unfinished", length=512),
                dict(action="go", text="<think>x</think><action>go</action>", length=10)]
        self.assertEqual(summarize(rows), dict(n=2, valid=1, at_limit=1,
                         reasoning_closed=1, complete_tags=1, generated=522))
