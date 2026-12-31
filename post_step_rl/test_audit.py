import unittest
from types import SimpleNamespace

from .audit import audit
from .evaluate import prompt


class Stub:
    def reset(self, task):
        self.state = SimpleNamespace(admissible_commands=["go"])
        return "room"

    def step(self, action):
        return "end", 1, True, {}


class TestAudit(unittest.TestCase):
    def test_validate_and_reject_corruption(self):
        step = dict(prompt=prompt("room", [], "room", ["go"]), executed="go", action="go",
                    done=True, won=1, observation="end", prompt_tokens=5, generation_tokens=3)
        row = dict(task="one", seed=1, split="valid_seen", steps=[step], success=1)
        def run(rows):
            return audit({"one": 1}, rows, "valid_seen", 1, Stub())
        self.assertEqual(run([row])["tokens"], 8)
        self.assertEqual(run([row])["answers_checked"], 0)
        raw = dict(step, answer="<action>go</action>")
        self.assertEqual(run([dict(row, steps=[raw])])["answers_checked"], 1)
        for answer in ("", "<action>unavailable</action>", raw["answer"] * 2):
            with self.assertRaises(ValueError):
                run([dict(row, steps=[dict(raw, answer=answer)])])
        react_row = dict(row, react=True, native_thinking=False,
                         steps=[dict(raw, prompt=prompt("room", [], "room", ["go"], True))])
        with self.assertRaises(ValueError):
            audit({"one": 1}, [react_row], "valid_seen", 1, Stub(), True)
        self.assertFalse(audit({"one": 1}, [react_row], "valid_seen", 1, Stub(), True, True)["native_thinking"])
        for rows in [[], [row, row], [dict(row, success=0)], [dict(row, seed=2)], [dict(row, react=True)],
                     [dict(row, steps=[dict(step, observation="other")])]]:
            with self.assertRaises(ValueError):
                run(rows)
