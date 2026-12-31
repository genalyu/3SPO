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
