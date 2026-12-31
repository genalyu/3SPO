import unittest
import torch
from .grpo import advantages, token_loss


class TestTrajectory(unittest.TestCase):
    def test_unequal_lengths(self):
        s, a = advantages([1, 0], [[False], [True, False]])
        values = torch.tensor([1., -.1, 0.])
        torch.testing.assert_close(s, values)
        torch.testing.assert_close(a, (values-values.mean())/(values.std()+1e-6))
        with self.assertRaises(ValueError):
            advantages([1, 0], [[], [False]])

    def test_mask_and_clipping(self):
        lp = torch.tensor([[0., 0., -100.]], requires_grad=True)
        old = torch.tensor([[-1., 0., 0.]])
        mask = torch.tensor([[True, True, False]])
        loss = token_loss(lp, old, lp.detach(), mask, 1.)
        loss.backward()
        torch.testing.assert_close(loss, torch.tensor(-2.2))
        torch.testing.assert_close(lp.grad, torch.tensor([[0., -1., 0.]]))

    def test_hgpo(self):
        self.test_group("hgpo")

    def test_group(self, method="grpo"):
        from .test_search import Game
        from .test_policy import Tiny
        from .policy import Group, Policy, logprobs
        from .grpo import train_group
        actor = Tiny()
        p = Policy(None, actor, Tiny(), torch.optim.SGD(actor.parameters(), lr=.1))
        def sample(q, n):
            win = len(events) < 2
            ids = torch.tensor([[0, int(win)]])
            lp = logprobs(actor, ids, 1).detach()
            text = "<action>go</action>" if win else "<action>wait</action>"
            return Group(p.version, (text,), ids, torch.ones_like(lp, dtype=torch.bool), lp, lp)
        p.sample = sample
        events = []
        self.assertEqual(train_group(Game(), "task", p, events.append, n=2, method=method), 1)
        self.assertEqual([x["behavior"] for x in events[:-1]], [0]*4)
        self.assertEqual(events[-1]["generation"], 4)
        self.assertEqual(p.version, 1)
        self.assertGreater(actor.logits[1].item(), actor.logits[0].item())
        from .trajectory_audit import audit
        tokens = 0
        for row in events:
            if row["event"] == "step":
                tokens += row["prompt_length"] + len(row["response_ids"])
            row.update(episode=0, task="x", tokens=tokens)
        manifest = dict(protocol=dict(mode=method), index=1, version=1, tokens=tokens)
        self.assertEqual(audit(events, manifest, n=2)["wins"], 1)
        for key, val in (("scores", [0.]*4), ("advantages", [0.]*4), ("version", 2)):
            with self.assertRaises(ValueError):
                audit(events[:-1]+[{**events[-1],key:val}], manifest, n=2)
        with self.assertRaises(ValueError):
            audit(events[:-1], manifest, n=2)
