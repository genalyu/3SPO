import unittest
import torch
from .hgpo import history_advantages


class HistoryTest(unittest.TestCase):
    def test_penalty_position(self):
        scores, a = history_advantages([["a","b"],["a","c"]], [1,0],
                                       [[False,True],[False,False]])
        torch.testing.assert_close(scores, torch.tensor([.95,.9,0.,0.]))
        torch.testing.assert_close(a, torch.tensor([1.,0.,-1.,0.]), atol=4e-6, rtol=0)

    def test_repeat(self):
        scores, a = history_advantages([["a","a"],["a"]], [1,0],
                                       [[False,False],[False]], mode="mean_norm")
        torch.testing.assert_close(a, scores-scores.mean(), atol=1e-6, rtol=0)
        with self.assertRaises(ValueError):
            history_advantages([["a"],["a"]], [1,0], [[True],[]])
