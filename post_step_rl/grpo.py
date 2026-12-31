"""Trajectory GRPO for ALFWorld with cross-step normalization per task."""
import torch
from .evaluate import parse, prompt
from .policy import score_rows
from .update import finish


def advantages(outcomes, invalid, penalty=.1):
    """Replicate the repository default compute_mean_std_cross_steps=True."""
    if len(outcomes) < 2 or len(outcomes) != len(invalid) or not all(invalid):
        raise ValueError("expected multiple nonempty trajectories")
    scores = torch.cat([torch.full((len(flags),), float(won), dtype=torch.float32)
                        - penalty * torch.tensor(flags, dtype=torch.float32)
                        for won, flags in zip(outcomes, invalid)])
    return scores, (scores - scores.mean()) / (scores.std() + 1e-6)


def token_loss(lp, old, ref, mask, advantage, clip=.2, beta=.01):
    ratio = (lp[mask] - old[mask]).exp()
    z = ref[mask] - lp[mask]
    kl = (z.exp() - z - 1).clamp(-10, 10)
    return (beta * kl - torch.minimum(ratio * advantage,
                                       ratio.clamp(1-clip, 1+clip) * advantage)).sum()


def train_group(game, task, policy, log, n=8, penalty=.1, method="grpo"):
    if method not in ("grpo", "hgpo"):
        raise ValueError("unknown trajectory method")
    anchors = []
    if n < 2 or policy.reuse_scores:
        raise ValueError("trajectory training needs multiple samples and detached scores")
    start = policy.version
    samples, outcomes, invalid = [], [], []
    for trajectory in range(n):
        anchors.append([])
        initial = obs = game.reset(task)
        history, flags = [], []
        while True:
            anchors[-1].append(obs)
            choices = sorted(game.state.admissible_commands)
            q = prompt(initial, history, obs, choices, react=policy.react)
            sample = policy.sample(q, 1)
            if sample.version != start or len(sample.texts) != 1:
                raise RuntimeError("inconsistent behavior policy")
            action = parse(sample.texts[0], choices)
            flags.append(action is None)
            action = action or "invalid action"
            history.append((obs, action))
            obs, won, done, _ = game.step(action)
            samples.append(sample)
            log(dict(event="step", trajectory=trajectory, step=len(history), anchor=anchors[-1][-1], prompt=q,
                     action=action, observation=obs, done=done, won=won, behavior=start,
                     prompt_length=sample.ids.shape[1]-sample.mask.shape[1],
                     response_ids=sample.ids[:, -sample.mask.shape[1]:][sample.mask].tolist(),
                     behavior_lp=sample.behavior[sample.mask].tolist(),
                     reference_lp=sample.reference[sample.mask].tolist()))
            if done:
                outcomes.append(won)
                invalid.append(flags)
                break
    if method == "hgpo":
        from .hgpo import history_advantages
        scores, adv = history_advantages(anchors, outcomes, invalid, penalty=penalty)
    else:
        scores, adv = advantages(outcomes, invalid, penalty)
    total = sum(int(s.mask.sum()) for s in samples)
    device = policy.actor.device
    policy.opt.zero_grad(set_to_none=True)
    for sample, a in zip(samples, adv):
        lp = score_rows(policy.actor, sample.ids.to(device), sample.mask, recompute=True)
        loss = token_loss(lp, sample.behavior.to(device), sample.reference.to(device),
                          sample.mask.to(device), a.to(device)) / total
        if not torch.isfinite(loss):
            raise FloatingPointError("nonfinite trajectory loss")
        loss.backward()
    finish(policy.opt)
    policy.version += 1
    log(dict(event="update", method=method, outcomes=outcomes, scores=scores.tolist(), advantages=adv.tolist(),
             lengths=list(map(len, invalid)), generation=total, version=policy.version))
    return sum(outcomes)
