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
