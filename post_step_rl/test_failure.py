import unittest
from .test_search import Game, Policy
from .core import Table
from .search import search


class TestFailure(unittest.TestCase):
    def test_failed_update_is_recorded_but_not_counted(self):
        class Broken(Policy):
            def learn(self, group, rewards):
                raise ValueError("unexpected skip")
        events = []
        table = Table(g=2)
        with self.assertRaisesRegex(ValueError, "unexpected skip"):
            search(Game(), "x", table, Broken(), events.append, max_groups=3)
        self.assertEqual(len(events), 1)
        event = events[0]
        self.assertEqual(event["event"], "failed_update")
        self.assertEqual(event["actions"], ["wait", "go"])
        self.assertEqual(event["rewards"], (0., .5))
        self.assertFalse(table.count)
