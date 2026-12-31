import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from .shop_index import document
from .shop import catalog, check_catalog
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

    def test_catalog(self):
        with TemporaryDirectory() as root:
            data = Path(root) / "data"
            data.mkdir()
            base = Path(root) / "web_agent_site"
            for key in ("shuffle_1000", "ins_v2_1000", "human_ins"):
                (data / ("items_" + key + ".json")).write_text("[]")
            with self.assertRaises(FileNotFoundError):
                catalog(base)
            for key in ("shuffle", "ins_v2"):
                (data / ("items_" + key + ".json")).write_text("[]")
            self.assertEqual(catalog(base)["file_path"], str(data.resolve() / "items_shuffle.json"))
        server = Fake().server
        server.all_products = range(100001)
        server.search_engine = SimpleNamespace(num_docs=1000)
        with self.assertRaises(ValueError):
            check_catalog(server)
        item = dict(asin="A1", Title="A", Description="B", BulletPoints=["C"],
                    options={"Size": ["L", "M"], "Color": ["Red"]})
        self.assertEqual(document(item)["contents"], "a b c size: l, m, and color: red")
