import unittest
from types import SimpleNamespace

import torch

from .policy import Group, Policy, action_mask, logprobs


class Tiny(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.logits = torch.nn.Parameter(torch.zeros(3))
        self.device = self.logits.device

    def forward(self, input_ids, use_cache, logits_to_keep):
        return SimpleNamespace(logits=self.logits.expand(len(input_ids), logits_to_keep, -1))


class TestPolicy(unittest.TestCase):
    def test_mask(self):
        tokens = torch.tensor([[1, 2, 0], [1, 1, 1], [0, 0, 0]])
        self.assertEqual(action_mask(tokens, [0, 2]).tolist(),
                         [[True, True, False], [True, True, True], [True, False, False]])

    def test_behavior_and_improvement(self):
        actor = Tiny()
        policy = Policy(None, actor, Tiny(), torch.optim.SGD(actor.parameters(), lr=.1))
        ids = torch.tensor([[2, 1], [2, 0]])
        probs = logprobs(actor, ids, 1).detach()
        group = Group(0, ("a", "b"), ids, torch.ones_like(probs, dtype=torch.bool), probs, probs)
        policy.learn(group, [1., 0.])
        self.assertEqual(policy.version, 1)
        self.assertGreater(logprobs(actor, ids, 1)[0].item(), probs[0].item())
        self.assertTrue(torch.equal(probs, logprobs(policy.reference, ids, 1)))

    def test_group_generation(self):
        actor = Tiny()
        actor.generation_config = SimpleNamespace(eos_token_id=2)

        def generate(input_ids, attention_mask, generation_config):
            count = generation_config.num_return_sequences
            return torch.cat([input_ids.expand(count, -1),
                              torch.tensor([[1, 2]]).expand(count, -1)], dim=1)

        class Tokenizer:
            pad_token_id = 0

            def apply_chat_template(self, *args, **kwargs):
                return "query"

            def __call__(self, *args, **kwargs):
                return SimpleNamespace(input_ids=torch.tensor([[1, 0]]))

            def batch_decode(self, tokens, **kwargs):
                return ["go"] * len(tokens)

        actor.generate = generate
        policy = Policy(Tokenizer(), actor, Tiny(), torch.optim.SGD(actor.parameters(), lr=.1))
        group = policy.sample("query", 3)
        self.assertEqual(group.texts, ("go",) * 3)
        self.assertEqual(group.behavior.shape, (3, 2))
        self.assertTrue(group.mask.all())
        self.assertEqual(policy.tokens, 12)

    def test_average_then_step(self):
        actor = Tiny()
        policy = Policy(None, actor, Tiny(), torch.optim.SGD(actor.parameters(), lr=.1))
        ids = torch.tensor([[2, 1], [2, 0]])
        probs = logprobs(actor, ids, 1).detach()
        g = Group(0, ("a", "b"), ids, torch.ones_like(probs, dtype=torch.bool), probs, probs)
        policy.learn_batch([(g, [0., 1.]), (g, [1., 0.])])
        self.assertEqual(policy.version, 1)
        self.assertTrue(torch.allclose(actor.logits, torch.zeros(3), atol=1e-7))
        policy.learn_batch([(g, [1., 0.]), (g, [1., 0.])])
        self.assertTrue(torch.allclose(actor.logits, torch.tensor([-.05, .05, 0.]), atol=1e-6))
