import unittest
from types import SimpleNamespace

import torch

from .policy import Group, Policy, action_mask, logprobs, score_rows


class Tiny(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.logits = torch.nn.Parameter(torch.zeros(3))
        self.device = self.logits.device

    def forward(self, input_ids, use_cache, logits_to_keep):
        return SimpleNamespace(logits=self.logits.expand(len(input_ids), logits_to_keep, -1))


class TestPolicy(unittest.TestCase):
    def test_winner_surrogate_only(self):
        from .update import group_loss
        def grad(mask, beta=0.):
            lp = torch.zeros(4, 1, requires_grad=True)
            loss = group_loss(lp, lp.detach(), torch.ones_like(lp), torch.ones_like(lp, dtype=torch.bool),
                              [0., 0., 1., 2.], beta=beta, protect=mask)
            return torch.autograd.grad(loss, lp)[0].flatten()
        original = grad(None)
        keep = [True, False, False, True]
        changed = grad(keep)
        self.assertGreater(original[0], 0.)
        self.assertEqual(changed[0], 0.)
        torch.testing.assert_close(original[1:], changed[1:])
        torch.testing.assert_close(grad(keep, .1)-changed, grad(None, .1)-original)
        with self.assertRaises(ValueError):
            grad([True])

    def test_nested_decoder_checkpoint(self):
        from .policy import checkpoint_decoder

        class Decoder(Tiny):
            def __init__(self):
                super().__init__()
                self.model = torch.nn.Module()
                self.model.language_model = torch.nn.Module()
                self.model.language_model.layers = torch.nn.ModuleList(
                    [torch.nn.Linear(3, 3), torch.nn.Linear(3, 3)])

            def forward(self, input_ids, use_cache, logits_to_keep):
                x = torch.nn.functional.one_hot(input_ids, 3).float()
                for layer in self.model.language_model.layers:
                    x = torch.tanh(layer(input=x))
                return SimpleNamespace(logits=x[:, -logits_to_keep:])

        actor = Decoder().eval()
        ids = torch.tensor([[1, 2, 0, 1], [0, 1, 2, 0]])
        mask = torch.tensor([[True, True], [True, False]])
        def gradients():
            actor.zero_grad(set_to_none=True)
            output = score_rows(actor, ids, mask, recompute=True)
            output.sum().backward()
            return [output.detach()] + [p.grad.clone() for p in actor.model.parameters()]
        before = gradients()
        keys = list(actor.state_dict())
        checkpoint_decoder(actor)
        for a, b in zip(before, gradients()):
            torch.testing.assert_close(a, b, rtol=0, atol=0)
        with torch.no_grad():
            torch.testing.assert_close(before[0], score_rows(actor, ids, mask))
        self.assertEqual(list(actor.state_dict()), keys)
        self.assertFalse(actor.training)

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
        other = Tiny()
        other.generate = generate
        other.generation_config = actor.generation_config
        fast = Policy(Tokenizer(), other, Tiny(), torch.optim.SGD(other.parameters(), lr=.1),
                      reuse_scores=True)
        for _ in range(2):
            def distinct(input_ids, attention_mask, generation_config):
                return torch.tensor([[1,0,1,2], [1,0,0,2], [1,0,2,0]])
            actor.generate = other.generate = distinct
            a, b = policy.sample("query", 3), fast.sample("query", 3)
            self.assertFalse(b.behavior.requires_grad)
            torch.testing.assert_close(a.behavior, b.behavior)
            policy.learn(a, [1., 0., .25])
            fast.learn(b, [1., 0., .25])
            self.assertIsNone(fast._cached)
            torch.testing.assert_close(actor.logits, other.logits)
        self.assertGreater(other.logits[1].item(), 0)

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

    def test_padding_equivalence(self):
        class Causal(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.weights = torch.nn.Parameter(torch.arange(16.).view(4, 4) / 10)
                self.sizes = []

            def forward(self, input_ids, use_cache, logits_to_keep):
                self.sizes.append((input_ids.shape[1], logits_to_keep))
                values = self.weights[input_ids].cumsum(1)
                return SimpleNamespace(logits=values[:, -logits_to_keep:])

        model = Causal()
        ids = torch.tensor([[1, 2, 3, 0, 0, 0], [2, 3, 1, 3, 0, 0], [1, 2, 1, 0, 1, 2]])
        mask = action_mask(ids[:, 2:], [3])
        full = logprobs(model, ids, 4)
        reference = torch.autograd.grad(full[mask].sum(), model.weights)[0]
        model.sizes.clear()
        scores = score_rows(model, ids, mask, recompute=True)
        self.assertEqual(model.sizes, [(2, 1), (3, 2), (5, 4)])
        torch.testing.assert_close(scores[mask], full[mask])
        self.assertEqual(scores[~mask].abs().sum().item(), 0)
        torch.testing.assert_close(torch.autograd.grad(scores[mask].sum(), model.weights)[0], reference)
        with self.assertRaises(ValueError):
            score_rows(model, ids, mask.flip(1))
