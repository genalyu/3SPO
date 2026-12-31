"""Compare two sets of replay-audited evaluation reports in percentage points."""
import argparse
import json
import math
from pathlib import Path
from statistics import mean, stdev


def summarize(values):
    n = len(values)
    if n not in (3, 5) or not all(map(math.isfinite, values)):
        raise ValueError("expected three or five finite seed scores")
    avg, sd = mean(values), stdev(values)
    half = {3: 4.3026527297, 5: 2.7764451052}[n] * sd / math.sqrt(n)
    return dict(mean=avg, sd=sd, ci95=[avg-half, avg+half])


def compare(left, right, seeds):
    expected = set(seeds)
    if len(expected) != len(seeds) or len(expected) not in (3, 5):
        raise ValueError("invalid seed plan")
    protocol = None
    arms = []
    for reports in (left, right):
        scores = {}
        for r in reports:
            seed, outcomes = r["seed"], r["outcomes"]
            if type(seed) is not int or seed in scores or seed not in expected:
                raise ValueError("duplicate or unexpected seed")
            key = (r["split"], r["react"], frozenset(outcomes), r.get("native_thinking", r["react"]))
            shards = r.get("shards", [])
            if shards:
                world = len(shards)
                for rank, shard in enumerate(shards):
                    if (shard["rank"], shard["world"], shard["sampling_seed"], shard["n"]) != (
                            rank, world, seed+rank, len(range(rank, r["n"], world))):
                        raise ValueError("invalid sampling assignment")
            key += (len(shards),)
            if protocol is None:
                protocol = key
            if key != protocol:
                raise ValueError("incompatible split, prompt or task inventory")
            n = {"valid_seen": 140, "valid_unseen": 134}[r["split"]]
            if len(outcomes) != n or r["n"] != n or any(
                    type(v) not in (bool, int) or v not in (0, 1) for v in outcomes.values()) or sum(outcomes.values()) != r["wins"]:
                raise ValueError("inconsistent audited counts")
            scores[seed] = 100 * r["wins"] / n
        if scores.keys() != expected:
            raise ValueError("missing seeds")
        arms.append([scores[s] for s in seeds])
    a, b = arms
    diff = [x-y for x, y in zip(a, b)]
    return dict(split=protocol[0], react=protocol[1], native_thinking=protocol[3], seeds=seeds,
                left=a, right=b, differences=diff, left_summary=summarize(a),
                right_summary=summarize(b), paired=summarize(diff))


def contrast(a, b):
    differences = [x-y for x, y in zip(a, b)]
    return dict(left=a, right=b, differences=differences, left_summary=summarize(a),
                right_summary=summarize(b), paired=summarize(differences))


def shopping(left, right, seeds):
    """Compute differences across paired seeds, never treating tasks as seeds."""
    if len(set(seeds)) != len(seeds) or len(seeds) not in (3, 5):
        raise ValueError("seed plan")
    protocol = None
    arms = []
    for reports in (left, right):
        records = {}
        for r in reports:
            seed = r["seed"]
            if type(seed) is not int or seed not in seeds or seed in records:
                raise ValueError("unexpected seed")
            shared = tuple(r["shared"]["tasks"])
            other = tuple(r["unshared"]["tasks"])
            if sorted(shared+other) != list(range(500)) or not 1 <= r["world"] <= 500:
                raise ValueError("invalid partition")
            identity = (r["inventory"], r["world"], shared, other)
            if protocol is None:
                protocol = identity
            if protocol != identity:
                raise ValueError("mismatched shopping protocol")
            scores = r["task_scores"]
            if len(scores) != 500 or not all(type(v) in (int, float) and 0 <= v <= 1 for v in scores):
                raise ValueError("bad task score")
            values = {}
            for name, ids in (("full", range(500)), ("shared", shared), ("unshared", other)):
                if not ids:
                    continue
                metrics = r if name == "full" else r[name]["metrics"]
                wins = sum(scores[i] == 1 for i in ids)
                score = sum(scores[i] for i in ids) / len(ids)
                if (metrics["wins"] != wins or metrics["n"] != len(ids) or
                        metrics["success"] != wins/len(ids) or
                        not math.isclose(metrics["score"], score, rel_tol=0, abs_tol=1e-12)):
                    raise ValueError("inconsistent shopping metrics")
                values[name+"_score"] = 100*score
                values[name+"_success"] = 100*wins/len(ids)
            records[seed] = values
        if set(records) != set(seeds):
            raise ValueError("missing seeds")
        arms.append(records)
    return dict(seeds=seeds, inventory=protocol[0], world=protocol[1],
                metrics={k: contrast(*[[arm[s][k] for s in seeds] for arm in arms])
                         for k in arms[0][seeds[0]]})


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--seeds", nargs="+", type=int, required=True)
    for arm in ("left", "right"):
        parser.add_argument("--"+arm, nargs="+", type=Path, required=True)
    parser.add_argument("--webshop", action="store_true")
    args = parser.parse_args()
    inputs = [[json.loads(p.read_text()) for p in paths] for paths in (args.left, args.right)]
    print(json.dumps((shopping if args.webshop else compare)(*inputs, args.seeds), allow_nan=False))
