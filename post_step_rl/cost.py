"""Decision costs and separate episode timing excluding checkpoint serialization."""
import argparse
import json
import math
from pathlib import Path
from .ledger import audit, require


def summarize(rows, final, previous=None):
    buckets = {}
    shopping = final["protocol"].get("webshop", False)
    times = []

    def observe():
        for row in rows:
            if row["event"] == "boundary":
                times.append(row.get("episode_seconds"))
            if row["event"] == "group":
                c, duration = row["cardinality"], row["decision_seconds"]
                require(type(c) is int and c >= 0, "action count")
                require(math.isfinite(duration) and duration > 0, "duration")
                key = next(k for limit, k in [(1,"0-1"), (5,"2-5"), (10,"6-10"),
                                              (20,"11-20"), (math.inf,"21+")] if c <= limit)
                if shopping:
                    key = "controls-" + key
                b = buckets.setdefault(key, dict(groups=0, seconds=0., candidates=0,
                                                 invalid=0, duplicate=0, distinct=0))
                actions = row["actions"]
                if shopping:
                    valid = [a for a, ok in zip(actions, row["valid"]) if ok]
                else:
                    valid = [a for a in actions if a != "invalid action"]
                distinct = len(set(valid))
                require(shopping or distinct <= c, "more valid actions than choices")
                b["groups"] += 1
                b["seconds"] += duration
                b["candidates"] += len(actions)
                b["invalid"] += len(actions) - len(valid)
                b["duplicate"] += len(valid) - distinct
                b["distinct"] += distinct
            yield row

    totals = audit(observe(), final, previous)
    require(totals["groups"] > 0 or totals["pruned"] > 0, "empty decisions")
    totals["timed_episodes"] = sum(t is not None for t in times)
    if times and all(t is not None for t in times):
        require(all(math.isfinite(t) and t > 0 for t in times), "episode duration")
        totals["training_seconds"] = sum(times)
        totals["updates_per_hour"] = 3600 * totals["updates"] / sum(times)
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
