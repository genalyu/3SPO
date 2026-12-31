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


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--seeds", nargs="+", type=int, required=True)
    for arm in ("left", "right"):
        parser.add_argument("--"+arm, nargs="+", type=Path, required=True)
    args = parser.parse_args()
    inputs = [[json.loads(p.read_text()) for p in paths] for paths in (args.left, args.right)]
    print(json.dumps(compare(*inputs, args.seeds), allow_nan=False))
