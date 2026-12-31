import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import torch

from .core import Table
from .train import resume, save, schedule


class TestTraining(unittest.TestCase):
    def test_schedule(self):
        keys = list(range(6))
        a = list(schedule(keys, 42, 12))
        self.assertEqual(a[:7], list(schedule(reversed(keys), 42, 7)))
        self.assertEqual(sorted(k for _, k in a[6:]), keys)

    @patch("torch.cuda.set_rng_state")
    @patch("torch.cuda.get_rng_state", return_value=torch.get_rng_state())
    def test_checkpoint(self, get_rng, set_rng):
        a = torch.nn.Parameter(torch.ones(2))
        opt = torch.optim.AdamW([a])
        a.sum().backward()
        opt.step()
        stub = SimpleNamespace(save_pretrained=lambda path: None)
        p = SimpleNamespace(actor=stub, tok=stub, version=7, tokens=5, opt=opt)
        table = Table()
        table.record(["x", "x"], True)
        with tempfile.TemporaryDirectory() as root:
            path = Path(root) / "snapshot"
            save(p, table, path, 3, {"seed": 42})
            p.version = 0
            p.opt = torch.optim.AdamW([a])
            target = Table()
            with self.assertRaises(ValueError):
                resume(p, target, path, {"seed": 43})
            self.assertEqual(resume(p, target, path, {"seed": 42}), 3)
            self.assertEqual(target.count["x"], 1)
            self.assertEqual(p.version, 7)
            self.assertEqual(p.opt.state[a]["step"], 1)
