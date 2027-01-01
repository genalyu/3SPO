import unittest
from types import SimpleNamespace

from .audit import audit, shard_records
from .evaluate import prompt


class Stub:
    def reset(self, task):
        self.state = SimpleNamespace(admissible_commands=["go"])
        return "room"

    def step(self, action):
        return "end", 1, True, {}


class TestAudit(unittest.TestCase):
    def test_valid_periodic_suffix(self):
        from .audit import tail_period
        a = dict(action="go", observation="room")
        b = dict(action="back", observation="hall")
        self.assertEqual(tail_period([a]*5), 0)
        self.assertEqual(tail_period([a]*6), 1)
        self.assertEqual(tail_period([b] + [a,b]*3), 2)
        self.assertEqual(tail_period([a,b]*2), 0)
        self.assertEqual(tail_period([a]*6 + [dict(a, observation="moved")]), 0)
        self.assertEqual(tail_period([dict(a, action=None)]*50), 0)
        self.assertEqual(tail_period([a,b,dict(a, observation="cellar")]*3), 3)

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
        for field, value in [("prompt_tokens", 2049), ("generation_tokens", 513),
                             ("prompt_tokens", True), ("generation_tokens", 0)]:
            with self.assertRaises(ValueError):
                run([dict(row, steps=[dict(raw, **{field:value})])])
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

    def test_interleaved_shards(self):
        import io
        import json
        def source(*rows):
            content = "".join(json.dumps(r)+"\n" for r in rows).encode()
            return SimpleNamespace(open=lambda mode: io.BytesIO(content))
        a, b, c = [dict(task=k) for k in "abc"]
        keys = dict.fromkeys("abc")
        meta = []
        valid = [source(c, a), source(dict(b, rank=1, world=2, sampling_seed=43))]
        self.assertEqual([r["task"] for r in shard_records(keys, valid, 42, meta)], list("cab"))
        self.assertEqual([r["n"] for r in meta], [2,1])
        for files in (valid[::-1], [source(a), source(b)], [source(a,c,c),source(b)],
                      [source(a,c),source(dict(b, rank=1, world=2, sampling_seed=42))]):
            with self.assertRaises(ValueError):
                list(shard_records(keys, files, 42, []))

    def test_invalid_breakdown(self):
        for answer, cause in [(None, "unrecorded"), ("<action>go", "no_match"),
                              ("<action>back</action>", "unavailable"),
                              ("<action>go</action>"*2, "multiple")]:
            step = dict(prompt=prompt("room", [], "room", ["go"]), executed="invalid action",
                        action=None, done=True, won=1, observation="end",
                        prompt_tokens=5, generation_tokens=512)
            if answer is not None:
                step["answer"] = answer
            row = dict(task="one", seed=1, split="valid_seen", steps=[step], success=1)
            r = audit({"one": 1}, [row], "valid_seen", 1, Stub())
            self.assertEqual(r["invalid_by_reason"][cause], 1)
            self.assertEqual(sum(r["invalid_by_reason"].values()), r["invalid"])
            self.assertEqual(r["invalid_at_limit"], 1)
