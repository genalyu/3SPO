import unittest
from concurrent.futures import Future
from .test_search import Game, Policy
from .core import Table
from .branch_pool import step_after_restore
from .search import search


class Split(Game):
    def siblings(self, task, node, choices, actions):
        futures = [Future() for _ in actions]
        for i in reversed(range(len(actions))):
            futures[i].set_result(step_after_restore(Game(), task, node.actions,
                                                      node.states, choices, actions[i]))
        return futures


class Four(Policy):
    def sample(self, q, n):
        from types import SimpleNamespace
        text = tuple("<action>"+a+"</action>" for a in ["wait","go","wait","go"])
        return SimpleNamespace(version=self.version, texts=text[:n])


class TestSiblings(unittest.TestCase):
    def test_identical_replay(self):
        for mode in ("immediate", "batch", "delayed"):
            def run(game):
                events = []
                stats, stack, pending = search(game, "x", Table(g=4), Four(),
                                                events.append, max_groups=10, mode=mode)
                for e in events:
                    e.pop("decision_seconds", None)
                return events, stats, stack, pending
            self.assertEqual(run(Game()), run(Split()))

    def test_reject_drift(self):
        with self.assertRaises(RuntimeError):
            step_after_restore(Game(), "x", (), ("0",), ["go"], "go")
        with self.assertRaises(ValueError):
            step_after_restore(Game(), "x", ("go",), ("0","0"), ["go","wait"], "go")
