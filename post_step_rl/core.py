"""State scores and deterministic action-prefix replay for 3SPO."""

import collections
import math


class Table:
    """Use complete observation strings as keys. Root depth is one."""

    def __init__(self, a=1, x=10, z=.1, g=8, k=.1):
        self.a, self.x, self.z, self.g, self.k = a, x, z, g, k
        self.count = collections.Counter()
        self.win = collections.Counter()

    def record(self, path, success):
        """Call once per completed path, after scoring the candidate group."""
        for state in set(path):
            self.count[state] += 1
            self.win[state] += int(success)

    def score(self, s, d):
        n, w = self.count[s], self.win[s]
        p = w / (n + 1e-8)
        if n - w >= self.x and p <= self.z:
            return 0.
        return d ** (-self.a * p)

    def size(self, path):
        return math.ceil(self.g * self.score(path[-1], len(path)))

    def rewards(self, path, children):
        """Children are (observation, terminal_success) pairs."""
        s, d = path[-1], len(path)
        current = self.score(s, d)
        weight = .5 * math.exp(-self.k * self.count[s])
        seen = set(path)
        return [
            weight * (q not in seen)
            + (.5 - weight) * (current - self.score(q, d + 1))
            + .5 * int(ok)
            for q, ok in children
        ]


def restore(env, task, actions, states):
    """Replay recorded actions on an adapter with reset(task) -> observation."""
    if len(states) != len(actions) + 1:
        raise ValueError("length")
    obs = env.reset(task)
    if obs != states[0]:
        raise ValueError("reset")
    for i, action in enumerate(actions):
        obs = env.step(action)[0]
        if obs != states[i + 1]:
            raise ValueError(i)
    return obs
