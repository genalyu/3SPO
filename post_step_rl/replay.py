"""Replay complete training searches from recorded response IDs, without model inference."""
import argparse
import json
from collections import Counter
from pathlib import Path
from types import SimpleNamespace

from .alfworld import Game, games
from .ledger import audit, require, chain
from .search import search
from .variants import from_args


class GateAudit:
    """Observe actual visits without changing the shared policy or DFS ordering."""
    def __init__(self, shared):
        self.shared = shared
        self.g, self.x, self.z = shared.g, shared.x, shared.z
        self.count = Counter()
        self.win = Counter()
        self.task = None

    def begin(self, task):
        self.task = task
        self.summary = Counter(only_other_history=0, would_open_local=0,
                               would_close_local=0, observed_closed=0, decisions=0)

    def record(self, path, won):
        self.shared.record(path, won)
        for s in set(path):
            key = (self.task, s)
            self.count[key] += 1
            self.win[key] += int(won)

    def rewards(self, path, children):
        return self.shared.rewards(path, children)

    def size(self, path):
        if self.task is None:
            raise ValueError("missing task")
        actual = self.shared.size(path)
        key = (self.task, path[-1])
        n, w = self.count[key], self.win[key]
        local_closed = n - w >= self.shared.x and w/(n+1e-8) <= self.shared.z
        self.summary["decisions"] += 1
        if not actual:
            self.summary["observed_closed"] += 1
            self.summary["only_other_history"] += n == 0
            self.summary["would_open_local"] += not local_closed
        elif local_closed:
            self.summary["would_close_local"] += 1
        return actual


class RecordedPolicy:
    def __init__(self, rows, decode, version=0):
        self.rows = iter(rows)
        self.version = version
        self.decode = decode
        self.current = None

    def sample(self, question, n):
        require(self.current is None, "unconsumed group")
        row = self.current = next(self.rows)
        require(row["event"] == "group" and row["prompt"] == question, "prompt")
        require(len(row["lengths"]) == n and row["behavior"] == self.version, "allocation")
        texts = []
        offset = 0
        for length in row["lengths"]:
            texts.append(self.decode(row["response_ids"][offset:offset+length]))
            offset += length
        require(offset == len(row["response_ids"]), "response lengths")
        return SimpleNamespace(texts=texts, version=self.version)

    def learn(self, *args):
        self.version += 1

    def learn_batch(self, groups):
        self.version += 1


def replay_episode(game, task, table, rows, decode, protocol, version=0, *, probe_shop=False):
    policy = RecordedPolicy(rows, decode, version)
    counter = Counter(invalid=0, duplicates=0, at_horizon=0)

    paths = {}
    def compare(event):
        row = policy.current if policy.current is not None else next(policy.rows)
        policy.current = None
        for key, value in event.items():
            if key == "decision_seconds":
                continue
            require(row[key] == (list(value) if isinstance(value, tuple) else value), key)
        if row["event"] == "group":
            flags = row["menu_valid"] if protocol.get("menu_floor") else row.get("valid", [a != "invalid action" for a in row["actions"]])
            valid = [a for a, ok in zip(row["actions"], flags) if ok]
            counter["invalid"] += len(row["actions"]) - len(valid)
            counter["duplicates"] += len(valid) - len(set(valid))
            counter["all_invalid"] += int(not valid)
            counter["at_limit"] += row["lengths"].count(512)
            counter["top_invalid"] += not flags[row["order"][0]]
            counter["winning_candidates"] += sum(row["won"])
        elif row["event"] == "outcome":
            key = tuple(row["actions"])
            require(key not in paths or paths[key] == row["won"], "inconsistent outcome")
            paths[key] = row["won"]
            counter["at_horizon"] += len(row["actions"]) == (30 if protocol.get("webshop") else 50)

    episode = GateAudit(table)
    episode.begin(getattr(table, "task", None) or "current")
    stats, stack, pending = search(
        game, task, episode, policy, compare, max_groups=protocol["max_groups"],
        mode=protocol["mode"], backtrack=not protocol["no_backtrack"],
        adaptive=not protocol["uniform"], max_outcomes=protocol["leaf_cap"],
        replay_probe=counter if probe_shop else None,
        protect_winners=protocol.get("protect_winners", False),
        winning_path=protocol.get("winning_path", False),
        require_win=protocol.get("require_win", False),
        cap_repeat=protocol.get("cap_repeat", False),
        menu_floor=protocol.get("menu_floor", False),
        floor_invalid=protocol.get("floor_invalid", False),
        unique_branches=protocol.get("unique_branches", False),
        react=protocol["react"], task_key=table.task if protocol.get("task_statistics") else None)
    require(not stack and not pending, "incomplete search")
    boundary = next(policy.rows)
    require(boundary["event"] == "boundary" and boundary["stats"] == stats, "boundary")
    if "episode_gates" in boundary:
        require(boundary["episode_gates"] == dict(episode.summary), "episode gates")
    require(boundary["version"] == policy.version, "update count")
    counter.update(unique_paths=len(paths), unique_wins=sum(paths.values()),
                   repeated_wins=stats["wins"] - sum(paths.values()))
    return dict(stats, **counter), policy.version


def main():
    from transformers import AutoTokenizer
    p = argparse.ArgumentParser()
    for name in ("root", "tokenizer", "run", "manifest", "output"):
        p.add_argument(name, type=Path)
    p.add_argument("--parent", action="append", type=Path, default=[],
                   help="previous run directories in chronological order")
    p.add_argument("--branch-workers", type=int, default=0, choices=range(8))
    p.add_argument("--probe-shop", action="store_true",
                   help="check sibling reuse against original WebShop traces")
    args = p.parse_args()
    manifest = json.loads(args.manifest.read_text())
    protocol = manifest["protocol"]
    require(not args.probe_shop or protocol.get("webshop"), "WebShop probe only")
    require(not protocol.get("resume"), "full history required")
    table = GateAudit(from_args(SimpleNamespace(**protocol)))
    tok = AutoTokenizer.from_pretrained(args.tokenizer, local_files_only=True)
    if protocol.get("webshop"):
        require(not args.branch_workers, "ALFWorld workers only")
        from .shop_game import training
        tasks, game, digest = training(args.root)
        require(digest == protocol["inventory"], "shopping inventory")
    else:
        tasks = games(args.root)["train"]
        if args.branch_workers:
            from .branch_pool import BranchGame
            game = BranchGame(args.branch_workers)
        else:
            game = Game()
    runs = args.parent + [args.run]
    totals = audit(chain(runs, manifest), manifest)
    try:
        import random
        rng, keys = random.Random(protocol["seed"]), sorted(tasks)
        version, summaries = 0, []
        from contextlib import closing
        with closing(chain(runs, manifest)) as rows:
            for i in range(manifest["index"]):
                if i % len(keys) == 0:
                    rng.shuffle(keys)
                key = keys[i % len(keys)]
                def checked():
                    while True:
                        row = next(rows)
                        require(row["task"] == key and row["episode"] == i, "task schedule")
                        yield row
                        if row["event"] == "boundary":
                            return
                table.begin(key)
                summary, version = replay_episode(
                    game, tasks[key], table, checked(),
                    lambda ids: tok.decode(ids, skip_special_tokens=True), protocol, version,
                    probe_shop=args.probe_shop)
                if args.probe_shop:
                    for kind, source in (("steps", "replays"), ("actions", "interactions")):
                        actual = summary.get("executed_" + kind, 0)
                        saved = summary.get("saved_" + kind, 0)
                        require(actual + saved == summary[source], "probe accounting")
                        print("probe", i, kind, actual, saved, flush=True)
                gates = table.summary
                require(gates["observed_closed"] == summary["pruned"], "gate mismatch")
                require(gates["decisions"] == summary["groups"] + summary["pruned"], "visits")
                print("paths", i, summary["outcomes"], summary["wins"],
                      summary["unique_paths"], summary["unique_wins"], flush=True)
                summaries.append(dict(task=key, gates=dict(gates), **summary))
                print("gates", i, gates["observed_closed"], gates["only_other_history"],
                      gates["would_open_local"], gates["would_close_local"], flush=True)
                print("replayed", i, *[summary[k] for k in ("groups", "outcomes", "wins",
                      "invalid", "duplicates", "at_horizon", "pruned")], flush=True)
            require(next(rows, None) is None and version == manifest["version"], "trailing events")
        with args.output.open("x") as dest:
            json.dump(dict(totals=totals, episodes=summaries), dest)
    finally:
        if args.branch_workers:
            game.shutdown()
        game.close()


if __name__ == "__main__":
    main()
