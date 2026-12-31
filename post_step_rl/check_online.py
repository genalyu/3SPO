"""Training-split integration run. Outputs diagnostics only, never evaluation scores."""
import argparse
import json
import random
import time
from pathlib import Path

import torch

from .alfworld import Game, games
from .core import Table
from .evaluate import load_model
from .policy import Policy, logprobs
from .search import search


class CheckedPolicy(Policy):
    def __init__(self, *args):
        super().__init__(*args)
        self.deltas = []

    def learn(self, group, rewards):
        super().learn(group, rewards)
        with torch.no_grad():
            ids = group.ids.to(self.actor.device)
            scores = torch.cat([logprobs(self.actor, row, group.mask.size(1)).cpu()
                                for row in ids.split(1)])
            delta = (scores - group.behavior)[group.mask].abs()
            if not torch.isfinite(delta).all():
                raise FloatingPointError("Nonfinite policy change")
            self.deltas.append(float(delta.max()))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("model", type=Path)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--groups", type=int, default=16)
    p.add_argument("--tasks", type=int, default=2)
    args = p.parse_args()
    torch.manual_seed(args.seed)
    random.seed(args.seed)
    train = list(games(args.root)["train"].items())
    random.shuffle(train)
    tok, actor = load_model(args.model)
    _, ref = load_model(args.model)
    opt = torch.optim.AdamW(actor.parameters(), lr=1e-6, foreach=False, weight_decay=0.)
    policy = CheckedPolicy(tok, actor, ref, opt)
    table = Table()
    game = Game()
    start = time.monotonic()
    try:
        with open("integration.jsonl", "x") as stream:
            for key, task in train[:args.tasks]:
                def record(event):
                    event.update(task=key, tokens=policy.tokens, elapsed=time.monotonic()-start)
                    stream.write(json.dumps(event) + "\n")
                    stream.flush()
                    if event["event"] == "group":
                        print("group", event["behavior"], event["after"],
                              len(set(event["rewards"])), policy.tokens, flush=True)
                stats, pending, _ = search(game, task, table, policy, record, max_groups=args.groups)
                record(dict(event="cutoff" if pending else "end", stats=stats,
                            remaining=len(pending), deltas=policy.deltas))
    finally:
        game.close()
    print("updates", policy.version, "changed", sum(d > 0 for d in policy.deltas),
          "peak", torch.cuda.max_memory_allocated(), flush=True)


if __name__ == "__main__":
    main()
