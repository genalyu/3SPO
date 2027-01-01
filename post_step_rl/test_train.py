import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import torch

from .core import Table
from .train import resume, save, schedule


class TestTraining(unittest.TestCase):
    def test_legacy_settings(self):
        from .ledger import canonical_protocol as canon
        old = dict(mode="immediate", seed=42)
        new = dict(old, parallel_trajectories=False, reference_device=0, branch_workers=7)
        self.assertEqual(canon(old), canon(new))
        for field, value in (("seed", 43), ("task_statistics", True),
                             ("reference_device", 1), ("mode", "delayed")):
            self.assertNotEqual(canon(old), canon(dict(new, **{field:value})))
        self.assertNotEqual(canon(dict(mode="hgpo")), canon(dict(mode="hgpo", win_reward=10)))
        with self.assertRaises(ValueError):
            canon(dict(new, branch_workers=9))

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

            manifest = json.loads((path / "complete.json").read_text())
            manifest["tokens"] += 1
            (path / "complete.json").write_text(json.dumps(manifest))
            with self.assertRaisesRegex(ValueError, "manifest mismatch"):
                resume(p, Table(), path, {"seed": 42})

    @patch("torch.cuda.set_rng_state")
    @patch("torch.cuda.get_rng_state", return_value=torch.get_rng_state())
    def test_unchanged_version(self, get_rng, set_rng):
        from .evaluate import checkpoint_source
        a = torch.nn.Parameter(torch.ones(2))
        opt = torch.optim.AdamW([a])
        a.sum().backward()
        opt.step()
        stub = SimpleNamespace(save_pretrained=lambda p: (p/"weights").touch())
        p = SimpleNamespace(actor=stub, tok=stub, version=1, tokens=5, opt=opt)
        table = Table()
        protocol = dict(seed=42, mode="immediate")
        with tempfile.TemporaryDirectory() as root:
            first, second, third = [Path(root)/f"step-{i}" for i in range(1, 4)]
            save(p, table, first, 1, protocol)
            table.record(["later"], True)
            p.tokens = 11
            save(p, table, second, 2, protocol)
            self.assertFalse((second/"weights").exists())
            self.assertEqual(checkpoint_source(second), first)
            target = Table()
            p.opt = torch.optim.AdamW([a])
            p.tokens = 0
            self.assertEqual(resume(p, target, second, protocol), 2)
            self.assertEqual((p.tokens, target.count["later"], p.opt.state[a]["step"]), (11, 1, 1))
            p.version += 1
            save(p, table, third, 3, protocol)
            self.assertEqual(checkpoint_source(third), third)
            marker = second/"complete.json"
            marker.write_text(json.dumps(dict(json.loads(marker.read_text()), version=3)))
            with self.assertRaises(ValueError):
                checkpoint_source(second)

    def test_history(self):
        from .ledger import chain
        protocol = dict(mode="immediate", seed=42)
        def checkpoint(i):
            return dict(protocol=protocol, index=i, tokens=20*i, version=i)
        with tempfile.TemporaryDirectory() as d:
            runs = [Path(d)/n for n in ("a", "b")]
            for i, root in enumerate(runs):
                root.mkdir()
                (root / "protocol.json").write_text(json.dumps(protocol))
                row = dict(episode=i, event="boundary", version=i+1, tokens=20*(i+1))
                (root / "events.jsonl").write_text(json.dumps(row)+"\n")
            (runs[0]/"step-1").mkdir()
            (runs[0]/"step-1"/"complete.json").write_text(json.dumps(checkpoint(1)))
            with (runs[0]/"events.jsonl").open("a") as stream:
                stream.write("interrupted tail")
            parent = runs[1]/"previous.json"
            parent.write_text(json.dumps(checkpoint(1)))
            self.assertEqual([r["episode"] for r in chain(runs, checkpoint(2))], [0,1])
            parent.write_text(json.dumps(dict(checkpoint(1), tokens=42)))
            with self.assertRaisesRegex(ValueError, "parent counters"):
                list(chain(runs, checkpoint(2)))

    def test_prior_episode_pruning(self):
        from .replay import GateAudit
        from .ledger import check_gates
        raw = Table()
        for i in range(10):
            raw.record(("shared",), False)
        shadow = GateAudit(raw)
        shadow.begin("other")
        self.assertEqual(shadow.size(("new",)), 8)
        self.assertEqual(shadow.size(("new", "shared")), 0)
        self.assertEqual(shadow.summary["only_other_history"], 1)
        self.assertEqual(raw.count["shared"], 10)
        stats = dict(groups=1, pruned=1)
        check_gates(dict(shadow.summary), stats)
        with self.assertRaises(ValueError):
            check_gates(dict(shadow.summary, would_open_local=0), stats)
