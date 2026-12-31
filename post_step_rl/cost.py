"""ALFWorld decision costs, excluding deferred updates and log serialization."""
import argparse
import json
import math
from pathlib import Path
from .ledger import audit, require


def summarize(rows, final, previous=None):
    buckets = {}

    def observe():
        for row in rows:
            if row["event"] == "group":
                c, duration = row["cardinality"], row["decision_seconds"]
                require(type(c) is int and c >= 0, "action count")
                require(math.isfinite(duration) and duration > 0, "duration")
                key = next(k for limit, k in [(1,"0-1"), (5,"2-5"), (10,"6-10"),
                                              (20,"11-20"), (math.inf,"21+")] if c <= limit)
                b = buckets.setdefault(key, dict(groups=0, seconds=0., candidates=0,
                                                 invalid=0, duplicate=0, distinct=0))
                actions = row["actions"]
                valid = [a for a in actions if a != "invalid action"]
                distinct = len(set(valid))
                require(distinct <= c, "more valid actions than choices")
                b["groups"] += 1
                b["seconds"] += duration
                b["candidates"] += len(actions)
                b["invalid"] += len(actions) - len(valid)
                b["duplicate"] += len(valid) - distinct
                b["distinct"] += distinct
            yield row

    totals = audit(observe(), final, previous)
    require(totals["groups"] > 0, "empty decisions")
    for b in buckets.values():
        n = b["groups"]
        b.update(share=n/totals["groups"], seconds_per_group=b["seconds"]/n,
                 candidates_per_group=b["candidates"]/n)
    totals["simulator_steps"] = totals["interactions"] + totals["replays"]
    totals["policy_tokens"] = totals["prompt"] + totals["generation"]
    return dict(totals=totals, buckets=buckets)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("events", type=Path)
    p.add_argument("manifest", type=Path)
    p.add_argument("--previous", type=Path)
    args = p.parse_args()
    with args.events.open() as stream:
        print(json.dumps(summarize(map(json.loads, stream), json.loads(args.manifest.read_text()),
                                   json.loads(args.previous.read_text()) if args.previous else None)))
