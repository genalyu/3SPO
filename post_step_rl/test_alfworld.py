import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

from .alfworld import Game, check, games


class MockWorld:
    def reset(self):
        self.i = 0
        return SimpleNamespace(feedback="root", admissible_commands=["a"])

    def step(self, action):
        self.i += 1
        return SimpleNamespace(feedback=str(self.i), admissible_commands=["a"], won=False), 0, False


class TestAdapter(unittest.TestCase):
    def test_time_limit(self):
        game = Game(limit=3)
        game.env = MockWorld()
        game.task = "sample"
        self.assertEqual(check(game, "sample"), ["a"] * 3)
        with self.assertRaises(RuntimeError):
            game.step("a")

    def test_split(self):
        with tempfile.TemporaryDirectory() as tmp:
            for key in ("train/a", "train/b", "train/movable", "valid_seen/c", "valid_unseen/d"):
                path = Path(tmp) / key / "game.tw-pddl"
                path.parent.mkdir(parents=True)
                path.write_text(json.dumps({"solvable": key != "train/b"}))
            self.assertEqual([list(v) for v in games(tmp).values()], [["a"], ["c"], ["d"]])
