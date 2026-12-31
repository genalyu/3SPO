import unittest
from types import SimpleNamespace
import torch
from .test_policy import Tiny
from .test_search import Game
from .policy import Policy, logprobs
from .grpo import train_group
from .trajectory_audit import audit


class TestParallel(unittest.TestCase):
    def test_ragged(self):
        class Early(Game):
            def step(self, action):
                return "1", 1, True, {}

        class Tokenizer:
            padding_side = "left"
            pad_token_id = 0

            def apply_chat_template(self, *args, **kwargs):
                return "test"

            def __call__(self, prompts, **kwargs):
                rows = [[1,1],[0,1]] if len(prompts)==2 else [[1]]
                ids = torch.tensor(rows)
                return SimpleNamespace(input_ids=ids, attention_mask=ids.ne(0).long())

            def batch_decode(self, tokens, **kwargs):
                return ["<action>go</action>" if tokens[0,0] == 1 else "<action>wait</action>"]

        actor = Tiny()
        actor.generation_config = SimpleNamespace(eos_token_id=2)
        calls = []

        def generate(input_ids, attention_mask, generation_config):
            calls.append(len(input_ids))
            suffix = [[1,2],[2,0]] if len(input_ids)==2 else [[2]]
            return torch.cat([input_ids, torch.tensor(suffix)], dim=1)

        actor.generate = generate
        policy = Policy(Tokenizer(), actor, Tiny(), torch.optim.SGD(actor.parameters(), lr=.1))
        records = []
        def log(row):
            row.update(task="x", episode=0)
            row.setdefault("tokens", policy.tokens)
            records.append(row)
        self.assertEqual(train_group([Early(), Game()], "x", policy, log, n=2), 1)
        self.assertIsNone(actor.logits.grad)
        self.assertEqual(calls, [2,1])
        self.assertEqual([r["tokens"] for r in records], [4,6,8,8])
        self.assertEqual([r["response_ids"] for r in records[:-1]], [[1,2],[2],[2]])
        report = audit(records, dict(protocol=dict(win_reward=10., invalid_penalty=.1, validity="format", mode="grpo"), index=1, version=1, tokens=8), n=2)
        self.assertEqual(report["generation"], 4)
        self.assertGreater(actor.logits[1].item(), actor.logits[2].item())
