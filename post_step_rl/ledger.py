"""Reconcile online event streams against the final checkpoint manifest."""
import argparse
import json
import math
from pathlib import Path


def require(ok, label):
    if not ok:
        raise ValueError(label)


def audit(rows, final, previous=None):
    protocol = final["protocol"]
    if previous is not None:
        require(previous["protocol"] == protocol, "protocol changed")
    initial = previous or dict(index=0, tokens=0, version=0)
    episode, tokens, version = (initial[k] for k in ("index", "tokens", "version"))
    immediate = protocol["mode"] == "immediate"
    require(immediate or protocol["mode"] in ("delayed", "batch"), "schedule")
    totals = dict(prompt=0, generation=0, groups=0, interactions=0, replays=0,
                  outcomes=0, wins=0, skipped=0, updates=0, discarded=0, pruned=0)
    task = None
    for row in rows:
        if task is None:
            task = row["task"]
            counts = {k: 0 for k in totals}
        require(row["task"] == task and row["episode"] == episode, "episode order")
        kind = row["event"]
        if kind == "group":
            lengths = row["lengths"]
            if protocol.get("webshop"):
                require(all(len(row[k]) == len(lengths) for k in
                            ("valid", "scores", "ended", "won", "terminal")), "shop group")
                for score, won, ended, done, valid in zip(row["scores"], row["won"],
                        row["ended"], row["terminal"], row["valid"]):
                    require(type(valid) is bool and type(ended) is bool and
                            0 <= score <= 1 and (not score or ended) and won == int(score == 1)
                            and done == (ended or len(row["prefix"]) == 29), "shop outcome")
            n, m = len(lengths), sum(lengths)
            require(n and all(1 <= x <= 512 for x in lengths) and
                    1 <= row["prompt_length"] <= (4096 if protocol.get("webshop") else 2048), "lengths")
            require(all(len(row[k]) == n for k in
                        ("rewards", "actions", "observations", "terminal", "won")), "group size")
            require(all(len(row[k]) == m for k in
                        ("behavior_lp", "reference_lp", "response_ids")), "token records")
            require(all(math.isfinite(x) for k in ("behavior_lp", "reference_lp", "rewards")
                        for x in row[k]), "nonfinite")
            require(row["group"] == counts["groups"] and row["behavior"] == version, "version")
            changed = len(set(row["rewards"])) > 1
            counts["updates" if changed else "skipped"] += 1
            version += int(immediate and changed)
            require(row["after"] == version, "update timing")
            counts["groups"] += 1
            counts["interactions"] += n
            counts["replays"] += n * len(row["prefix"])
            prompt = n * row["prompt_length"]
            counts["prompt"] += prompt
            counts["generation"] += m
            tokens += prompt + m
        elif kind == "outcome":
            counts["outcomes"] += 1
            counts["wins"] += row["won"]
        elif kind == "boundary":
            stats = row["stats"]
            if protocol["mode"] == "batch":
                counts["updates"] = int(counts["updates"] > 0)
            require(not row["pending"] and not row["frontier"], "interrupted")
            for k in ("pruned", "discarded"):
                counts[k] = stats[k]
                require(counts[k] >= 0, k)
            require(stats["complete"] == (counts["discarded"] == 0) and
                    stats["budget_end"] == bool(counts["discarded"]), "boundary type")
            if counts["discarded"]:
                require(counts["outcomes"] == protocol["leaf_cap"], "leaf budget")
            for k, v in counts.items():
                if k not in ("prompt", "generation"):
                    require(stats[k] == v, k)
                totals[k] += v
            if not immediate:
                version += counts["updates"]
            require(row["version"] == version, "boundary version")
            episode += 1
            task = None
        else:
            raise ValueError("unknown event")
        require(tokens == row["tokens"], "token counter")
    require(task is None and episode > initial["index"], "unfinished stream")
    require((episode, tokens, version) == tuple(final[k] for k in
            ("index", "tokens", "version")), "checkpoint mismatch")
    return totals


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("events", type=Path)
    p.add_argument("manifest", type=Path)
    p.add_argument("--previous", type=Path)
    args = p.parse_args()
    with args.events.open() as stream:
        print(json.dumps(audit(map(json.loads, stream), json.loads(args.manifest.read_text()),
                               json.loads(args.previous.read_text()) if args.previous else None)))
