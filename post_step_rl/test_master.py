import io
import unittest
import torch
from .master import MasterAdamW


class MasterTest(unittest.TestCase):
    def test_rounding_and_resume(self):
        p = torch.nn.Parameter(torch.full((2, 5), .02, dtype=torch.bfloat16))
        q = torch.nn.Parameter(torch.ones(2, dtype=torch.bfloat16))
        ref = torch.nn.Parameter(p.detach().float())
        other = torch.nn.Parameter(q.detach().float())
        opt = MasterAdamW([p, q], 1e-6, chunk=4)
        baseline = torch.optim.AdamW([ref, other], lr=1e-6, weight_decay=0., foreach=False)
        for i in range(100):
            opt.zero_grad()
            baseline.zero_grad(set_to_none=True)
            p.grad = torch.full_like(p, .1 if i % 5 else .2)
            ref.grad = p.grad.float()
            if i % 3:
                q.grad = torch.ones_like(q)
                other.grad = q.grad.float()
            opt.step()
            baseline.step()
            if i == 48:
                data = io.BytesIO()
                torch.save(opt.state_dict(), data)
                data.seek(0)
                state = torch.load(data, weights_only=True)
                with self.assertRaises(ValueError):
                    MasterAdamW([p, q], 1e-6, chunk=5).load_state_dict(state)
                opt = MasterAdamW([p, q], 1e-6, chunk=4)
                opt.load_state_dict(state)
            torch.testing.assert_close(torch.cat(opt.masters),
                                       torch.cat([ref.flatten(), other]), atol=0, rtol=0)
            self.assertTrue(torch.equal(p, ref.bfloat16()))
        self.assertFalse(torch.equal(p, torch.full_like(p, .02)))

    def test_partition_resume_and_corruption(self):
        from pathlib import Path
        from tempfile import TemporaryDirectory
        p = torch.nn.Parameter(torch.arange(19, dtype=torch.bfloat16))
        a = MasterAdamW([p], 1e-4, chunk=3)
        p.grad = torch.ones_like(p)
        a.step()
        q = torch.nn.Parameter(p.detach().clone())
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            state = a.save_parts(root, width=2)
            self.assertEqual(len(state["parts"]), 4)
            b = MasterAdamW([q], 1e-4, chunk=3)
            b.load_parts(root, state)
            q.grad = torch.ones_like(q)
            a.step()
            b.step()
            torch.testing.assert_close(torch.cat(a.masters), torch.cat(b.masters), rtol=0, atol=0)
            (root/"adam-000002.pt").write_bytes(b"broken")
            with self.assertRaisesRegex(ValueError, "corrupt optimizer"):
                b.load_parts(root, state)
