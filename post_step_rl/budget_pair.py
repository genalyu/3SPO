"""Paired online timing budgets computed from checkpoint-linked event histories."""
import argparse
import json
from pathlib import Path
from statistics import mean

from .ledger import audit, chain, canonical_protocol, require
from .paired import contrast


def read(spec, mode):
    marker = json.loads(Path(spec["manifest"]).read_text())
    protocol = canonical_protocol(marker["protocol"])
    require(protocol.pop("mode") == mode, "unexpected timing arm")
    require(protocol.get("leaf_cap") is None, "truncated search")
    tasks = []
    def rows():
        for row in chain([Path(p) for p in spec["runs"]], marker):
            if row["event"] == "boundary":
                tasks.append(row["task"])
            yield row
    totals = audit(rows(), marker)
    require(not totals["discarded"] and marker["index"] == len(tasks), "incomplete search")
    return dict(protocol=protocol, tasks=tasks, totals=totals,
                simulator_steps=totals["interactions"]+totals["replays"],
                policy_tokens=totals["prompt"]+totals["generation"],
                updates=totals["updates"], candidates=totals["interactions"])


def compare(left, right, seeds):
    require(len(seeds) in (3,5) and len(set(seeds)) == len(seeds), "seed plan")
    setting = None
    arms = []
    for records in (left, right):
        by_seed = {}
        for record in records:
            config = dict(record["protocol"])
            seed = config.pop("seed")
            require(type(seed) is int and seed in seeds and seed not in by_seed, "seed")
            if setting is None:
                setting = config
            require(config == setting, "non-timing setting changed")
            by_seed[seed] = record
        require(set(by_seed) == set(seeds), "missing seeds")
        arms.append([by_seed[s] for s in seeds])
    paired_tasks = []
    for a, b in zip(*arms):
        n = min(len(a["tasks"]), len(b["tasks"]))
        require(n > 0 and a["tasks"][:n] == b["tasks"][:n], "different task order")
        paired_tasks.append([len(a["tasks"]), len(b["tasks"])])
    result = {}
    for key in ("simulator_steps", "policy_tokens", "updates", "candidates"):
        a, b = [[row[key] for row in arm] for arm in arms]
        require(all(type(x) is int and x >= 0 for x in a+b), "negative or fractional budget")
        result[key] = contrast(a, b)
        result[key]["relative_to_immediate_pct"] = (
            100*(mean(b)-mean(a))/mean(a) if mean(a) else None)
    return dict(seeds=seeds, episode_counts=paired_tasks, budgets=result,
                order=["immediate", "delayed"])


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("plan", type=Path)
    p.add_argument("output", type=Path)
    args = p.parse_args()
    plan = json.loads(args.plan.read_text())
    result = compare(*[[read(spec, mode) for spec in plan[mode]]
                       for mode in ("immediate", "delayed")], plan["seeds"])
    with args.output.open("x") as stream:
        json.dump(result, stream, allow_nan=False)
