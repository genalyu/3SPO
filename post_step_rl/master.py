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

    def save_parts(self, root, width=24):
        """Write bounded Adam partitions and finish every transfer before publication."""
        from concurrent.futures import ThreadPoolExecutor
        import io
        import hashlib

        if width < 1:
            raise ValueError("partition width")
        state = self.state_dict()
        masters = state.pop("masters")
        moments = state["adam"].pop("state")
        if state["adam"]["param_groups"][0]["params"] != list(range(len(masters))):
            raise ValueError("unexpected parameter order")

        def write(i):
            stop = min(len(masters), i + width)
            stream = io.BytesIO()
            torch.save((masters[i:stop], {j: moments[j] for j in range(i, stop) if j in moments}), stream)
            buf = stream.getbuffer()
            digest = hashlib.sha256(buf).hexdigest()
            target = root / f"adam-{i:06d}.pt"
            with target.open("xb") as dest:
                if dest.write(buf) != len(buf):
                    raise IOError("short write")
            if target.stat().st_size != len(buf):
                raise IOError("incomplete optimizer transfer")
            return (i, stop, len(buf), digest)

        with ThreadPoolExecutor(3) as pool:
            state["parts"] = list(pool.map(write, range(0, len(masters), width)))
        return state

    def load_parts(self, root, state):
        import io
        import hashlib
        masters, moments = [], {}
        for i, stop, size, digest in state["parts"]:
            if i != len(masters) or not i < stop <= len(self.masters):
                raise ValueError("partition order")
            buf = (root / f"adam-{i:06d}.pt").read_bytes()
            if len(buf) != size or hashlib.sha256(buf).hexdigest() != digest:
                raise ValueError("corrupt optimizer partition")
            values, part = torch.load(io.BytesIO(buf), weights_only=True, map_location="cpu")
            if len(values) != stop-i or any(not i <= j < stop for j in part):
                raise ValueError("partition contents")
            masters.extend(values)
            moments.update(part)
        self.load_state_dict(dict(state, masters=masters, adam=dict(state["adam"], state=moments)))
