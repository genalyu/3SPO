import unittest
import torch
from .core import Table
from .update import group_loss


class RewardPrecision(unittest.TestCase):
    def test_late_novelty_and_repeated_action(self):
        table = Table()
        for _ in range(176):
            table.record(("root", "other"), True)
        rewards = table.rewards(("root",), [("root", False), ("other", False)])
        self.assertLess(*rewards)
        self.assertEqual(torch.tensor(rewards, dtype=torch.float32).unique().numel(), 1)
        lp = torch.zeros(2, 1, requires_grad=True)
        mask = torch.ones_like(lp, dtype=torch.bool)
        loss = group_loss(lp, lp.detach(), lp.detach(), mask, rewards)
        self.assertIsNotNone(loss)
        loss.backward()
        self.assertGreater(lp.grad[0].item(), 0)
        self.assertAlmostEqual(lp.grad.sum().item(), 0., places=6)
        self.assertIsNone(group_loss(lp, lp, lp, mask, [rewards[0]] * 2))
        self.assertIsNone(group_loss(lp[:1], lp[:1], lp[:1], mask[:1], rewards[:1]))
