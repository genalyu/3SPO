"""History-based advantages for terminal-reward ALFWorld trajectories."""
from collections import defaultdict
import torch


def history_advantages(anchors, outcomes, invalid, *, penalty=.1, gamma=.95,
                       history=2, mode="mean_std_norm", exact_ties=True):
    if mode not in ("mean_std_norm", "mean_norm") or history < 0:
        raise ValueError("unexpected history options")
    if not (len(anchors) == len(outcomes) == len(invalid) >= 2):
        raise ValueError("incomplete trajectory group")
    groups = defaultdict(list)
    returns, flags = [], []
    for path, won, bad in zip(anchors, outcomes, invalid):
        if not path or len(path) != len(bad):
            raise ValueError("incomplete action history")
        value = float(won)
        values = []
        for _ in path:
            values.append(value)
            value *= gamma
        offset = len(returns)
        returns.extend(reversed(values))
        flags.extend(bad)
        for i in range(len(path)):
            for k in range(1, min(history+1, i+1)+1):
                groups[tuple(path[i+1-k:i+1])].append(offset+i)
    scores = torch.tensor(returns, dtype=torch.float32) - penalty * torch.tensor(flags, dtype=torch.float32)
    weighted = torch.zeros_like(scores)
    weights = torch.zeros_like(scores)
    for key, indices in groups.items():
        if len(indices) < 2:
            continue
        rewards = scores[indices]
        if exact_ties and rewards.max() == rewards.min():
            continue
        a = rewards - rewards.mean()
        if mode == "mean_std_norm":
            a /= rewards.std(unbiased=False) + 1e-6
        # Upstream weights each nonzero group by suffix length plus one.
        weight = len(key) + 1
        weighted[indices] += weight * a
        weights[indices] += weight * (a != 0)
    return scores, weighted / (weights + 1e-6)
