"""Validate complete ALFWorld evaluation records and summarize by split and seed."""
import argparse
import json
from pathlib import Path

from .alfworld import Game, games
from .evaluate import parse, prompt


def check_row(row, game, task):
    if row["success"] not in (0, 1) or not 1 <= len(row["steps"]) <= 50:
        raise ValueError("invalid episode")
    history = []
    observation = initial = game.reset(task)
    for step in row["steps"]:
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


def audit(tasks, rows, split, seed, game, react=False):
    seen = {}
    steps = invalid = tokens = answers = at_limit = repeats = 0
    for row in rows:
        key = row["task"]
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
        previous = None
        for s in row["steps"]:
            answers += int("answer" in s)
            at_limit += int(s["generation_tokens"] == 512)
            repeats += int(previous is not None and previous == s["action"])
            previous = s["action"]
            steps += 1
            invalid += int(s["action"] is None)
            tokens += s["prompt_tokens"] + s["generation_tokens"]
    if seen.keys() != tasks.keys() or not seen:
        raise ValueError("incomplete task set")
    if answers not in (0, steps):
        raise ValueError("partial answer records")
    return dict(answers_checked=answers, generation_at_limit=at_limit, repeats=repeats,
                react=react, split=split, seed=seed, n=len(seen), wins=sum(seen.values()),
                steps=steps, invalid=invalid, tokens=tokens, outcomes=seen)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("files", nargs="+", type=Path)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--split", choices=["valid_seen", "valid_unseen"], required=True)
    p.add_argument("--seed", type=int, required=True)
    p.add_argument("--react", action="store_true")
    p.add_argument("--legacy-no-answers", action="store_true")
    args = p.parse_args()
    tasks = games(args.root)[args.split]
    if len(tasks) != {"valid_seen": 140, "valid_unseen": 134}[args.split]:
        raise ValueError("wrong task count")

    def records():
        for path in args.files:
            with path.open() as stream:
                for line in stream:
                    yield json.loads(line)

    game = Game()
    try:
        report = audit(tasks, records(), args.split, args.seed, game, args.react)
    finally:
        game.close()
    if not args.legacy_no_answers and report["answers_checked"] != report["steps"]:
        raise ValueError("missing raw answers")
    with args.output.open("x") as f:
        json.dump(report, f, sort_keys=True)
    print("verified", report["n"], report["steps"], flush=True)


if __name__ == "__main__":
    main()
