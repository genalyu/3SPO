import unittest

import torch

from .core import Table, restore
from .update import update


class ReplayEnv:
    def reset(self, task):
        self.s = task
        return task

    def step(self, action):
        self.s += action
        return self.s, 0, False, {}


class TestCore(unittest.TestCase):
    def test_path(self):
        m = Table()
        self.assertEqual(m.size(['a']), 8)
        self.assertEqual(m.rewards(['a', 'b'], [('a', 0), ('b', 0), ('c', 0), ('d', 1)]),
                         [0., 0., .5, 1.])

    def test_depth_and_gate(self):
        m = Table()
        m.record(['a', 'b', 'a'], True)
        self.assertEqual(m.count['a'], 1)
        self.assertAlmostEqual(m.score('a', 2), .5)
        for _ in range(10):
            m.record(['c'], False)
        self.assertEqual(m.size(['c']), 0)
        self.assertAlmostEqual(m.score('a', 2), .5)

    def test_replay(self):
        self.assertEqual(restore(ReplayEnv(), 1, [2, 4], [1, 3, 7]), 7)
        with self.assertRaises(ValueError):
            restore(ReplayEnv(), 1, [2], [1, 4])

    def test_step(self):
        x = torch.nn.Parameter(torch.zeros(2))
        opt = torch.optim.SGD([x], lr=.1)
        v = x.log_softmax(0)[:, None]
        mask = torch.ones_like(v, dtype=torch.bool)
        self.assertFalse(update(opt, v, v, v, mask, [1, 1]))
        self.assertEqual(x.abs().sum().item(), 0)
        self.assertTrue(update(opt, v, v, v, mask, [1, 0]))
        self.assertGreater(x[0].item(), x[1].item())
