"""Configurable score and reward controls for online training."""
import math

from .core import Table


class Variant(Table):
    def __init__(self, *, alpha=1., failures=10, threshold=.1, group_size=8,
                 decay=.1, fixed=None, terminal=.5, scale=.5, omit=None, guard_closed=False):
        super().__init__(alpha, failures, threshold, group_size, decay)
        if not all(map(math.isfinite, (alpha, threshold, decay, terminal, scale))) or not (
                alpha > 0 and failures > 0 and 0 <= threshold <= 1 and group_size > 0
                and decay >= 0 and terminal >= 0 and scale > 0):
            raise ValueError("invalid score or reward settings")
        if fixed is not None and (len(fixed) != 2 or not all(
                math.isfinite(w) and w >= 0 for w in fixed) or not math.isclose(sum(fixed), .5)):
            raise ValueError("expected two weights summing to 0.5")
        if omit not in (None, "novelty", "shape"):
            raise ValueError("unknown reward ablation")
        self.guard_closed = guard_closed
        self.fixed, self.terminal, self.scale, self.omit = fixed, terminal, scale, omit

    def rewards(self, path, children):
        s, d = path[-1], len(path)
        current = self.score(s, d)
        novelty = .5 * math.exp(-self.k * self.count[s])
        novelty, shape = self.fixed or (novelty, .5 - novelty)
        if self.omit == "novelty":
            novelty = 0.
        if self.omit == "shape":
            shape = 0.
        seen = set(path)
        def delta(q, ok):
            successor = self.score(q, d+1)
            # A failure-based pruning decision is not evidence of progress.
            if self.guard_closed and not ok and successor == 0:
                return 0.
            return current - successor

        return [(self.scale / .5) * (novelty * (q not in seen)
                + shape * delta(q, ok) + self.terminal * int(ok))
                for q, ok in children]


def options(parser):
    parser.add_argument("--alpha", type=float, default=1.)
    parser.add_argument("--failures", type=int, default=10)
    parser.add_argument("--threshold", type=float, default=.1)
    parser.add_argument("--group-size", type=int, default=8)
    parser.add_argument("--decay", type=float, default=.1)
    parser.add_argument("--fixed", type=float, nargs=2)
    parser.add_argument("--terminal", type=float, default=.5)
    parser.add_argument("--scale", type=float, default=.5)
    parser.add_argument("--guard-closed", action="store_true",
                        help="Zero the shaping term for unsuccessful closed successors")
    parser.add_argument("--omit", choices=["novelty", "shape"])


def from_args(args):
    return Variant(guard_closed=getattr(args, "guard_closed", False), **{k: getattr(args, k) for k in (
        "alpha", "failures", "threshold", "group_size", "decay", "fixed", "terminal",
        "scale", "omit")})
