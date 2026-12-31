import unittest
from types import SimpleNamespace
from .test_shop_eval import Session
from .shop_game import ShopGame
from .test_search import Policy
from .search import search
from .core import Table


class Shopping(unittest.TestCase):
    def test_group_and_restore(self):
        def project(text):
            return ["search[blue]"], [int("go" in text[0])]
        game = ShopGame(Session(), project, ("{task_description}", "{action_history}"))
        for task, expected, wins in [(0, 1., 2), (1, .6, 0)]:
            events = []
            stats, stack, pending = search(game, task, Table(g=2), Policy(), events.append,
                                          max_groups=4)
            self.assertFalse(stack or pending)
            groups = [r for r in events if r["event"] == "group"]
            self.assertEqual(groups[0]["prompt"], "task"+str(task))
            self.assertEqual(groups[-1]["scores"], [expected, expected])
            self.assertEqual(groups[-1]["valid"], [False, True])
            self.assertEqual(groups[-1]["ended"], [True, True])
            self.assertEqual(stats["wins"], wins)
            self.assertEqual(stats["replays"], 4*task)
