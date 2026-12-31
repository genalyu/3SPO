"""Independently reset and replay every held-out shopping session from raw answers."""
import argparse
import json
from pathlib import Path

from .shop import Session, create, indices, inventory
from .shop_eval import episodes, summarize


def verify(row, session, project, templates):
    task = row["task"]
    summarize([row], [task])
    steps = iter(row["steps"])

    def recorded(prompts):
        step = next(steps, None)
        if step is None or prompts != [step["prompt"]]:
            raise ValueError(f"prompt mismatch on {task}")
        return [(step["answer"], step["prompt_tokens"], step["generation_tokens"])]

    rebuilt, = episodes([session], [task], recorded, project, templates)
    if any(row.get(k) != v for k, v in rebuilt.items()):
        raise ValueError(f"transition mismatch on {task}")


def overlap_report(rows, manifest):
    """Keep the official test set intact and stratify by instruction-product identity."""
    test, train = manifest["test"], set(manifest["train"])
    shared = set(test) & train
    if len(shared) != manifest["shared_keys"]:
        raise ValueError("overlap count mismatch")
    if any(type(row["task"]) is not int for row in rows):
        raise ValueError("expected integer task IDs")
    rows = sorted(rows, key=lambda r: r["task"])
    report = summarize(rows, range(len(test)))
    report["task_scores"] = [r["score"] for r in rows]
    report["shared_keys"] = len(shared)
    for flag, label in [(True, "shared"), (False, "unshared")]:
        ids = [i for i, key in enumerate(test) if (key in shared) == flag]
        subset = [rows[i] for i in ids]
        report[label] = dict(tasks=ids, metrics=summarize(subset, ids) if ids else None)
    return report


def audit(paths, seed, session, manifest, project, templates):
    rows = []
    for rank, path in enumerate(paths):
        if json.loads((path/"inventory.json").read_text()) != manifest:
            raise ValueError("inventory mismatch")
        tasks = indices("test", seed, rank, len(paths))
        with (path/"episodes.jsonl").open() as f:
            part = [json.loads(line) for line in f]
        if summarize(part, tasks) != json.loads((path/"metrics.json").read_text()):
            raise ValueError("shard summary mismatch")
        for row in part:
            if (row["seed"], row["rank"], row["world"], row["inventory"]) != (
                    seed, rank, len(paths), manifest["sha256"]):
                raise ValueError("shard identity mismatch")
            verify(row, session, project, templates)
        rows.extend(part)
    if len(manifest["test"]) != 500 or len(manifest["train"]) != 11587:
        raise ValueError("wrong split size")
    report = overlap_report(rows, manifest)
    return dict(seed=seed, inventory=manifest["sha256"], world=len(paths), **report)


def main():
    from .shop_projection import webshop_projection
    from .shop_prompt import WEBSHOP_TEMPLATE_NO_HIS, WEBSHOP_TEMPLATE
    parser = argparse.ArgumentParser()
    parser.add_argument("paths", type=Path, nargs="+", help="shards in rank order")
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    env = create()
    manifest = inventory(env.server.goals)
    result = audit(args.paths, args.seed, Session(env, manifest["sha256"], "test"),
                   manifest, webshop_projection, (WEBSHOP_TEMPLATE_NO_HIS, WEBSHOP_TEMPLATE))
    with args.output.open("x") as stream:
        json.dump(result, stream, allow_nan=False)
    print("replayed", result["n"], result["wins"], result["score"])


if __name__ == "__main__":
    main()
