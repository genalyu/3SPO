"""Validate complete ALFWorld evaluation records and summarize by split and seed."""
import argparse
import hashlib
import json
from pathlib import Path

from .alfworld import Game, games
from .evaluate import action_matches, parse, prompt


def check_row(row, game, task):
    if row["success"] not in (0, 1) or not 1 <= len(row["steps"]) <= 50:
        raise ValueError("invalid episode")
    history = []
    observation = initial = game.reset(task)
    for step in row["steps"]:
        for key, limit in (("prompt_tokens", 2048), ("generation_tokens", 512)):
            if type(step[key]) is not int or not 1 <= step[key] <= limit:
                raise ValueError("invalid token count")
        choices = sorted(game.state.admissible_commands)
        if step["prompt"] != prompt(initial, history, observation, choices, row.get("react", False)):
            raise ValueError("prompt mismatch")
        action = step["action"]
        if "answer" in step and parse(step["answer"], choices) != action:
            raise ValueError("parsed action mismatch")
        if action is not None and action not in choices:
            raise ValueError("unavailable action")
        if step["executed"] != (action or "invalid action"):
            raise ValueError("execution mismatch")
        history.append((observation, step["executed"]))
        observation, won, done, _ = game.step(step["executed"])
        if (observation, won, done) != (step["observation"], step["won"], step["done"]):
            raise ValueError("replay mismatch")
    if not done or won != row["success"]:
        raise ValueError("invalid terminal outcome")


def tail_period(steps):
    """Shortest repeated suffix of valid action/feedback pairs, not engine states.

    Require at least three full cycles and six steps. A changed observation
    breaks a repetition even if the same admissible command was executed.
    """
    pairs = [(s["action"], s["observation"]) for s in steps]
    for period in range(1, len(pairs) // 3 + 1):
        length = max(6, 3 * period)
        if len(pairs) < length:
            continue
        tail = pairs[-length:]
        if all(a is not None for a, _ in tail) and tail[period:] == tail[:-period]:
            return period
    return 0


def audit(tasks, rows, split, seed, game, react=False, no_native_thinking=False):
    native = react and not no_native_thinking
    seen = {}
    failed_periods = {}
    causes = dict(unrecorded=0, no_match=0, multiple=0, unavailable=0)
    capped_invalid = 0
    steps = invalid = tokens = answers = at_limit = repeats = 0
    for row in rows:
        key = row["task"]
        if row.get("native_thinking", react) != native:
            raise ValueError("unexpected native thinking mode")
        if row.get("react", False) != react:
            raise ValueError("unexpected prompt mode")
        if (row["split"], row["seed"]) != (split, seed):
            raise ValueError("unexpected split or seed")
        if key not in tasks or key in seen:
            raise ValueError("unexpected or duplicate task")
        try:
            check_row(row, game, tasks[key])
        except Exception as exc:
            raise ValueError(f"task {key} failed verification") from exc
        seen[key] = row["success"]
        if not row["success"]:
            failed_periods[key] = tail_period(row["steps"])
        previous = None
        for s in row["steps"]:
            answers += int("answer" in s)
            at_limit += int(s["generation_tokens"] == 512)
            repeats += int(previous is not None and previous == s["action"])
            previous = s["action"]
            steps += 1
            if s["action"] is None:
                invalid += 1
                capped_invalid += int(s["generation_tokens"] == 512)
                if "answer" not in s:
                    causes["unrecorded"] += 1
                else:
                    count = len(action_matches(s["answer"]))
                    causes["no_match" if not count else
                           "multiple" if count > 1 else "unavailable"] += 1
            tokens += s["prompt_tokens"] + s["generation_tokens"]
    if seen.keys() != tasks.keys() or not seen:
        raise ValueError("incomplete task set")
    if answers not in (0, steps):
        raise ValueError("partial answer records")
    return dict(invalid_by_reason=causes, invalid_at_limit=capped_invalid,
                failed_tail_periods=failed_periods,
                periodic_failures=sum(p > 0 for p in failed_periods.values()),
                constant_failures=sum(p == 1 for p in failed_periods.values()),
                answers_checked=answers, generation_at_limit=at_limit, repeats=repeats,
                react=react, native_thinking=native, split=split, seed=seed, n=len(seen), wins=sum(seen.values()),
                steps=steps, invalid=invalid, tokens=tokens, outcomes=seen)


def shard_records(tasks, files, seed, metadata):
    """Reconstruct original strided assignment even for records predating rank fields."""
    keys, world = list(tasks), len(files)
    if not 1 <= world <= len(keys):
        raise ValueError("invalid shard count")
    for rank, path in enumerate(files):
        expected = set(keys[rank::world])
        digest = hashlib.sha256()
        with path.open("rb") as stream:
            for line in stream:
                digest.update(line)
                row = json.loads(line)
                if row["task"] not in expected:
                    raise ValueError(f"wrong or duplicate task in shard {rank}")
                expected.remove(row["task"])
                if any(k in row for k in ("rank", "world", "sampling_seed")):
                    if (row.get("rank"), row.get("world"), row.get("sampling_seed")) != (
                            rank, world, seed+rank):
                        raise ValueError("shard metadata mismatch")
                yield row
        if expected:
            raise ValueError(f"missing tasks in shard {rank}")
        metadata.append(dict(rank=rank, world=world, sampling_seed=seed+rank,
                             n=len(keys[rank::world]), sha256=digest.hexdigest()))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("files", nargs="+", type=Path)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--split", choices=["valid_seen", "valid_unseen"], required=True)
    p.add_argument("--seed", type=int, required=True)
    p.add_argument("--react", action="store_true")
    p.add_argument("--legacy-no-answers", action="store_true")
    p.add_argument("--no-native-thinking", action="store_true")
    args = p.parse_args()
    if args.no_native_thinking and not args.react:
        p.error("--no-native-thinking requires --react")
    tasks = games(args.root)[args.split]
    if len(tasks) != {"valid_seen": 140, "valid_unseen": 134}[args.split]:
        raise ValueError("wrong task count")

    metadata = []
    game = Game()
    try:
        report = audit(tasks, shard_records(tasks, args.files, args.seed, metadata), args.split, args.seed, game, args.react, args.no_native_thinking)
    finally:
        game.close()
    if not args.legacy_no_answers and report["answers_checked"] != report["steps"]:
        raise ValueError("missing raw answers")
    report["shards"] = metadata
    with args.output.open("x") as f:
        json.dump(report, f, sort_keys=True)
    print("verified", report["n"], report["steps"], report["wins"], report["invalid"], flush=True)


if __name__ == "__main__":
    main()
