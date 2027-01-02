"""Single-process, single-group optimizer step for the reference implementation."""

import torch


def group_loss(logp, behavior, reference, mask, rewards, clip=.2, beta=.01, *, protect=None):
    """Inputs are [candidate, token] log probabilities and a boolean action mask.

    Behavior probabilities must come from sampling. Reference is the frozen
    policy. The caller refreshes rollout weights before sampling the next group.
    """
    # Search ranks Python floats. Preserve their differences through normalization.
    r = torch.as_tensor(rewards, device=logp.device, dtype=torch.float64).detach()
    if logp.ndim != 2 or not (logp.shape == behavior.shape == reference.shape == mask.shape):
        raise ValueError("inconsistent token shapes")
    if r.shape != (len(logp),) or mask.dtype != torch.bool:
        raise ValueError("expected one reward per candidate and a boolean mask")
    if len(r) < 2 or r.max() == r.min():
        return None
    lengths = mask.sum(1)
    if (lengths == 0).any():
        raise ValueError("empty action")
    centered = r - r[0]
    advantage = ((centered - centered.mean()) / (centered.std(unbiased=False) + 1e-8)).float()
    if protect is not None:
        keep = torch.as_tensor(protect, device=logp.device)
        if keep.shape != advantage.shape or keep.dtype != torch.bool:
            raise ValueError("expected one boolean per candidate")
        # Only the surrogate changes. Keep the original normalization and KL.
        advantage = torch.where(keep, advantage.clamp_min(0.), advantage)
    delta = (logp.float() - behavior.detach().float()).masked_fill(~mask, 0.)
    ratio = delta.exp()
    surrogate = torch.minimum(
        ratio * advantage[:, None],
        ratio.clamp(1 - clip, 1 + clip) * advantage[:, None],
    )
    z = (reference.detach().float() - logp.float()).masked_fill(~mask, 0.)
    loss = ((beta * (z.expm1() - z) - surrogate) * mask).sum(1).div(lengths).mean()
    if not torch.isfinite(loss):
        raise FloatingPointError("nonfinite loss")
    return loss


def update(opt, logp, behavior, reference, mask, rewards, clip=.2, beta=.01):
    loss = group_loss(logp, behavior, reference, mask, rewards, clip, beta)
    if loss is None:
        return False
    opt.zero_grad(set_to_none=True)
    loss.backward()
    finish(opt)
    return True


def finish(opt):
    params = [p for group in opt.param_groups for p in group["params"] if p.grad is not None]
    torch.nn.utils.clip_grad_norm_(params, 1., error_if_nonfinite=True)
    opt.step()
