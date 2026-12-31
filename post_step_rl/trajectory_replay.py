"""Replay trajectory baselines from response tokens and compare task identity."""
import argparse
import json
from pathlib import Path

from .alfworld import Game, games
from .evaluate import parse, prompt
from .ledger import require
from .trajectory_audit import audit
from .train import schedule


def replay(rows, game, tasks, protocol, count, decode):
    summaries = []
    for episode, key in schedule(tasks, protocol["seed"], count):
        lengths, outcomes = [], []
        for i in range(8):
            initial = obs = game.reset(tasks[key])
            history = []
            while True:
                row = next(rows)
                require((row["event"], row["task"], row["episode"], row["trajectory"]) ==
                        ("step", key, episode, i), "schedule")
                choices = sorted(game.state.admissible_commands)
                q = prompt(initial, history, obs, choices, react=protocol["react"])
                require(q == row["prompt"] and obs == row["anchor"], "context")
                action = parse(decode(row["response_ids"]), choices) or "invalid action"
                require(action == row["action"], "parsed action")
                history.append((obs, action))
                obs, won, done, _ = game.step(action)
                require((obs, won, done) == (row["observation"], row["won"], row["done"]), "transition")
                if done:
                    lengths.append(len(history))
                    outcomes.append(int(won))
                    break
        update = next(rows)
        require(update["event"] == "update" and update["outcomes"] == outcomes, "reward")
        summaries.append(dict(task=key, lengths=lengths, outcomes=outcomes))
        print("verified", episode, sum(lengths), sum(outcomes), flush=True)
    require(next(rows, None) is None, "extra rows")
    return summaries


def main():
    from transformers import AutoTokenizer
    p = argparse.ArgumentParser()
    for name in ("root", "tokenizer", "run", "manifest", "output"):
        p.add_argument(name, type=Path)
    args = p.parse_args()
    manifest = json.loads(args.manifest.read_text())
    events = args.run / "events.jsonl"
    with events.open() as stream:
        totals = audit(map(json.loads, stream), manifest)
    tok = AutoTokenizer.from_pretrained(args.tokenizer, local_files_only=True)
    game = Game()
    try:
        with events.open() as stream:
            episodes = replay(map(json.loads, stream), game, games(args.root)["train"],
                              manifest["protocol"], manifest["index"],
                              lambda ids: tok.decode(ids, skip_special_tokens=True))
        with args.output.open("x") as dest:
            json.dump(dict(totals=totals, episodes=episodes), dest)
    finally:
        game.close()


if __name__ == "__main__":
    main()
