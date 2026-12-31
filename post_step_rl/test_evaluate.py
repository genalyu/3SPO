import io
import json
import unittest
from types import SimpleNamespace
from unittest.mock import patch

from .evaluate import evaluate, parse, prompt


class Fake:
    def reset(self, task):
        self.left = task
        self.state = SimpleNamespace(admissible_commands=["look"])
        return "room"

    def step(self, action):
        self.left -= 1
        return "room", int(action == "look" and not self.left), not self.left, {}

    def close(self):
        pass


class TestEval(unittest.TestCase):
    def test_prompt_modes(self):
        example = ("task", [], "room", ["go"])
        self.assertNotIn("<think>", prompt(*example))
        self.assertIn("<think>", prompt(*example, react=True))

    def test_parse(self):
        allowed = ["look"]
        self.assertEqual(parse("<action> look </action>", allowed), "look")
        self.assertIsNone(parse("<action>jump</action>", allowed))
        self.assertIsNone(parse("<action>look</action>" * 2, allowed))

    @patch("post_step_rl.evaluate.Game", Fake)
    def test_dynamic_batch(self):
        f = io.StringIO()
        evaluate([("a", 3), ("b", 1), ("c", 1)],
                 lambda q: [("<action>look</action>", 10, 3)] * len(q), f, 2, 42, "train")
        rows = [json.loads(line) for line in f.getvalue().splitlines()]
        self.assertEqual([r["task"] for r in rows], ["b", "c", "a"])
        self.assertEqual([len(r["steps"]) for r in rows], [1, 1, 3])
        self.assertTrue(all(r["success"] for r in rows))
        self.assertTrue(all(s["answer"] == "<action>look</action>" for r in rows for s in r["steps"]))

    @patch("post_step_rl.evaluate.Game", Fake)
    def test_prompt_preserved_without_native_thinking(self):
        f = io.StringIO()
        evaluate([("a", 1)], lambda q: [("<action>look</action>", 10, 3)],
                 f, 1, 42, "train", react=True, no_native_thinking=True)
        row = json.loads(f.getvalue())
        self.assertFalse(row["native_thinking"])
        self.assertIn("<think>", row["steps"][0]["prompt"])
