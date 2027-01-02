"""Trajectory GRPO for ALFWorld with cross-step normalization per task."""
import re
import torch
from .evaluate import parse, prompt
from .policy import score_rows
from .update import finish


def offered(action, available):
    """Check the displayed menu, independently of markup and transition success."""
    match = re.fullmatch(r"(search|click)\[(.+)\]", action)
    if not match or not match[2].strip():
        return False
    if match[1] == "search":
        return bool(available["has_search_bar"])
    return match[2].lower() in {item.lower() for item in available["clickables"]}


def advantages(outcomes, invalid, penalty=.1, *, exact_ties=True):
    """Replicate the repository default compute_mean_std_cross_steps=True."""
    if len(outcomes) < 2 or len(outcomes) != len(invalid) or not all(invalid):
        raise ValueError("expected multiple nonempty trajectories")
    scores = torch.cat([torch.full((len(flags),), float(won), dtype=torch.float32)
                        - penalty * torch.tensor(flags, dtype=torch.float32)
                        for won, flags in zip(outcomes, invalid)])
    if exact_ties and scores.max() == scores.min():
        return scores, torch.zeros_like(scores)
    return scores, (scores - scores.mean()) / (scores.std() + 1e-6)


def token_loss(lp, old, ref, mask, advantage, clip=.2, beta=.01):
    ratio = (lp[mask] - old[mask]).exp()
    z = ref[mask] - lp[mask]
    kl = (z.exp() - z - 1).clamp(-10, 10)
    return (beta * kl - torch.minimum(ratio * advantage,
                                       ratio.clamp(1-clip, 1+clip) * advantage)).sum()


def question(game, initial, history, obs, choices, react):
    if hasattr(game, "question"):
        return game.question(history, obs)
    return prompt(initial, history, obs, choices, react=react)


def project(game, text, choices):
    if hasattr(game, "parse"):
        return game.parse(text)
    valid = ("<action>" in text.lower() and "</action>" in text.lower() and
             "<think>" in text and "</think>" in text and not re.search(r"[\u4e00-\u9fff]", text))
    return parse(text, choices) or "invalid action", valid


def collect(games, task, policy, *, menu=False):
    """Advance each independent game once per batch and retain trajectory order."""
    if len(set(map(id, games))) != len(games):
        raise ValueError("games must be independent")
    initial = [g.reset(task) for g in games]
    obs = initial.copy()
    paths = [[] for _ in games]
    history = [[] for _ in games]
    active = list(range(len(games)))
    while active:
        choices = [sorted(games[i].state.admissible_commands) for i in active]
        prompts = [question(games[i], initial[i], history[i], obs[i], a, react=policy.react)
                   for i, a in zip(active, choices)]
        batch = policy.sample_many(prompts)
        if len(batch) != len(active):
            raise ValueError("incomplete rollout batch")
        remaining = []
        for i, q, a, sample in zip(active, prompts, choices, batch):
            action, valid = project(games[i], sample.texts[0], a)
            listed = offered(action, games[i].available) if menu else None
            history[i].append((obs[i], action))
            next_obs, won, done, info = games[i].step(action)
            paths[i].append((obs[i], q, sample, action, next_obs, won, done, valid, info, listed))
            obs[i] = next_obs
            if not done:
                remaining.append(i)
        active = remaining
    return paths


def train_group(game, task, policy, log, n=8, penalty=.1, method="grpo", *, penalize_unexecutable=False, exact_ties=True):
    if method not in ("grpo", "hgpo"):
        raise ValueError("unknown trajectory method")
    anchors = []
    if n < 2 or policy.reuse_scores:
        raise ValueError("trajectory training needs multiple samples and detached scores")
    start = policy.version
    samples, outcomes, invalid = [], [], []
    counter = policy.tokens
    paths = None
    menu = penalize_unexecutable and hasattr(game[0] if isinstance(game, list) else game, "question")
    if isinstance(game, list):
        if len(game) != n:
            raise ValueError("wrong environment count")
        paths = collect(game, task, policy, menu=menu)
    for trajectory in range(n):
        anchors.append([])
        initial = obs = game.reset(task) if paths is None else paths[trajectory][0][0]
        history, flags = [], []
        while True:
            anchors[-1].append(obs)
            if paths is None:
                choices = sorted(game.state.admissible_commands)
                q = question(game, initial, history, obs, choices, react=policy.react)
                sample = policy.sample(q, 1)
                action, valid = project(game, sample.texts[0], choices)
                listed = offered(action, game.available) if menu else None
                next_obs, won, done, info = game.step(action)
            else:
                _, q, sample, action, next_obs, won, done, valid, info, listed = paths[trajectory][len(history)]
            if sample.version != start or len(sample.texts) != 1:
                raise RuntimeError("inconsistent behavior policy")
            flags.append(not listed if menu else action == "invalid action" if penalize_unexecutable else not valid)
            history.append((obs, action))
            obs = next_obs
            samples.append(sample)
            counter += sample.ids.shape[1]-sample.mask.shape[1]+int(sample.mask.sum())
            log(dict(event="step", tokens=counter, format_valid=valid,
                     **({"menu_valid": listed} if menu else {}),
                     **({"task_score": info["task_score"], "terminal": info["terminal"]} if hasattr(game if paths is None else game[trajectory], "question") else {}), trajectory=trajectory, step=len(history), anchor=anchors[-1][-1], prompt=q,
                     action=action, observation=obs, done=done, won=won, behavior=start,
                     prompt_length=sample.ids.shape[1]-sample.mask.shape[1],
                     response_ids=sample.ids[:, -sample.mask.shape[1]:][sample.mask].tolist(),
                     behavior_lp=sample.behavior[sample.mask].tolist(),
                     reference_lp=sample.reference[sample.mask].tolist()))
            if done:
                outcomes.append(won)
                invalid.append(flags)
                break
    if paths is not None and counter != policy.tokens:
        raise ValueError("batch token mismatch")
    rewards = [10. * won for won in outcomes]
    if method == "hgpo":
        from .hgpo import history_advantages
        client = game[0] if isinstance(game, list) else game
        mode = "mean_norm" if hasattr(client, "question") else "mean_std_norm"
        scores, adv = history_advantages(anchors, rewards, invalid, penalty=penalty, mode=mode, exact_ties=exact_ties)
    else:
        scores, adv = advantages(rewards, invalid, penalty, exact_ties=exact_ties)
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
    policy.opt.zero_grad(set_to_none=True)
    policy.version += 1
    log(dict(event="update", method=method, outcomes=outcomes, scores=scores.tolist(), advantages=adv.tolist(),
             lengths=list(map(len, invalid)), generation=total, version=policy.version))
    return sum(outcomes)
