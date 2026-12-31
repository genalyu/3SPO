"""Replay complete training searches from recorded response IDs, without model inference."""
import argparse
import json
from collections import Counter
from pathlib import Path
from types import SimpleNamespace

from .alfworld import Game, games
from .ledger import audit, require
from .search import search
from .variants import from_args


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


def replay_episode(game, task, table, rows, decode, protocol, version=0):
    policy = RecordedPolicy(rows, decode, version)
    counter = Counter(invalid=0, duplicates=0, at_horizon=0)

    def compare(event):
        row = policy.current if policy.current is not None else next(policy.rows)
        policy.current = None
        for key, value in event.items():
            if key == "decision_seconds":
                continue
            require(row[key] == (list(value) if isinstance(value, tuple) else value), key)
        if row["event"] == "group":
            valid = [a for a in row["actions"] if a != "invalid action"]
            counter["invalid"] += len(row["actions"]) - len(valid)
            counter["duplicates"] += len(valid) - len(set(valid))
            counter["all_invalid"] += int(not valid)
            counter["at_limit"] += row["lengths"].count(512)
            counter["top_invalid"] += row["actions"][row["order"][0]] == "invalid action"
            counter["winning_candidates"] += sum(row["won"])
        elif row["event"] == "outcome":
            counter["at_horizon"] += len(row["actions"]) == 50

    stats, stack, pending = search(
        game, task, table, policy, compare, max_groups=protocol["max_groups"],
        mode=protocol["mode"], backtrack=not protocol["no_backtrack"],
        adaptive=not protocol["uniform"], max_outcomes=protocol["leaf_cap"],
        react=protocol["react"])
    require(not stack and not pending, "incomplete search")
    boundary = next(policy.rows)
    require(boundary["event"] == "boundary" and boundary["stats"] == stats, "boundary")
    require(boundary["version"] == policy.version, "update count")
    return dict(stats, **counter), policy.version


def main():
    from transformers import AutoTokenizer
    p = argparse.ArgumentParser()
    for name in ("root", "tokenizer", "run", "manifest", "output"):
        p.add_argument(name, type=Path)
    args = p.parse_args()
    manifest = json.loads(args.manifest.read_text())
    protocol = manifest["protocol"]
    require(not protocol.get("resume"), "full history required")
    table = from_args(SimpleNamespace(**protocol))
    tok = AutoTokenizer.from_pretrained(args.tokenizer, local_files_only=True)
    tasks = games(args.root)["train"]
    events = args.run / "events.jsonl"
    with events.open() as stream:
        totals = audit(map(json.loads, stream), manifest)
    game = Game()
    try:
        import random
        rng, keys = random.Random(protocol["seed"]), sorted(tasks)
        version, summaries = 0, []
        with events.open() as stream:
            rows = iter(map(json.loads, stream))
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
                summary, version = replay_episode(
                    game, tasks[key], table, checked(),
                    lambda ids: tok.decode(ids, skip_special_tokens=True), protocol, version)
                summaries.append(dict(task=key, **summary))
                print("replayed", i, *[summary[k] for k in ("groups", "outcomes", "wins",
                      "invalid", "duplicates", "at_horizon", "pruned")], flush=True)
            require(next(rows, None) is None and version == manifest["version"], "trailing events")
        with args.output.open("x") as dest:
            json.dump(dict(totals=totals, episodes=summaries), dest)
    finally:
        game.close()


if __name__ == "__main__":
    main()
