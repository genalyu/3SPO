"""FP32 AdamW on CPU with BF16 model copies and bounded gradient staging."""
import torch


class MasterAdamW:
    def __init__(self, parameters, lr, chunk=4_194_304):
        self.params = [p for p in parameters if p.requires_grad and p.numel()]
        if chunk <= 0 or not self.params:
            raise ValueError("invalid chunk or empty parameter set")
        self.param_groups = [{"params": self.params}]
        self.views = []
        self.masters = []
        self.chunk = chunk
        for p in self.params:
            if not p.is_contiguous():
                raise ValueError("noncontiguous model parameter")
            for view in p.detach().view(-1).split(chunk):
                self.views.append(view)
                self.masters.append(view.to(device="cpu", dtype=torch.float32, copy=True))
        self.inner = torch.optim.AdamW(self.masters, lr=lr, weight_decay=0., foreach=False)

    def zero_grad(self, set_to_none=True):
        if not set_to_none:
            raise ValueError("requires set_to_none")
        for p in self.params:
            p.grad = None

    @torch.no_grad()
    def step(self):
        # Each slice owns its own moments and advances once per parent update.
        group = self.inner.param_groups[0]
        index = 0
        try:
            for p in self.params:
                count = (p.numel() + self.chunk - 1) // self.chunk
                if p.grad is None:
                    index += count
                    continue
                for grad in p.grad.detach().reshape(-1).split(self.chunk):
                    master = self.masters[index]
                    group["params"] = [master]
                    master.grad = grad.cpu().float()
                    self.inner.step()
                    master.grad = None
                    self.views[index].copy_(master.to(p.dtype))
                    index += 1
        finally:
            group["params"] = self.masters

    def state_dict(self):
        return dict(chunk=self.chunk, shapes=[list(p.shape) for p in self.params],
                    masters=self.masters, adam=self.inner.state_dict())

    @torch.no_grad()
    def load_state_dict(self, state):
        if (state["chunk"] != self.chunk or state["shapes"] != [list(p.shape) for p in self.params]
                or len(state["masters"]) != len(self.masters)):
            raise ValueError("master layout mismatch")
        for dst, src, view in zip(self.masters, state["masters"], self.views):
            if src.shape != dst.shape or src.dtype != torch.float32 or not torch.equal(
                    view.cpu(), src.to(view.dtype)):
                raise ValueError("master and actor mismatch")
            dst.copy_(src)
        self.inner.load_state_dict(state["adam"])
