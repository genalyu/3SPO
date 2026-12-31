import unittest
from types import SimpleNamespace

from .shop import inventory, indices, Session


class Fake:
    session_prefix = None

    def __init__(self):
        self.server = SimpleNamespace(user_sessions={}, goals=[
            dict(asin=str(i), instruction_text=str(i)) for i in range(12087)])

    def reset(self, session):
        self.session = str(session)
        self.server.user_sessions.setdefault(self.session, dict(goal=self.server.goals[session]))
        return "home", None

    def step(self, action):
        score = {"buy": 1, "partial": .6}.get(action, 0)
        return "page", score, bool(score), None


class WebShopTest(unittest.TestCase):
    def test_partitions(self):
        train = [i for rank in range(4) for i in indices("train", 17, rank, 4)]
        self.assertEqual(sorted(train), list(range(500, 12087)))
        self.assertEqual(indices("test", 9), indices("test", 1))
        env = Fake()
        digest = inventory(env.server.goals)["sha256"]
        env.server.goals.reverse()
        with self.assertRaises(ValueError):
            Session(env, digest, "test")

    def test_outcomes(self):
        env = Fake()
        game = Session(env, inventory(env.server.goals)["sha256"], "test")
        with self.assertRaises(ValueError):
            game.reset(500)
        game.reset(0)
        env.server.user_sessions["0"]["done"] = True
        game.reset(0)
        self.assertNotIn("done", env.server.user_sessions["0"])
        _, win, done, info = game.step("partial")
        self.assertEqual((win, done, info["task_score"]), (0, True, .6))
        game.reset(1)
        self.assertEqual(game.step("buy")[1], 1)
        game.reset(2)
        for i in range(30):
            self.assertEqual(game.step("wait")[2], i == 29)
        with self.assertRaises(ValueError):
            game.step("buy")
