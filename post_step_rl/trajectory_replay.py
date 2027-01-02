"""Replay trajectory baselines from response tokens and compare task identity."""
import argparse
import re
from collections import Counter
import json
from pathlib import Path

from .alfworld import Game, games
from .grpo import project, question
from .ledger import require
from .trajectory_audit import audit
from .train import schedule


def offered(action, available):
    """Check the displayed menu, independently of markup and transition success."""
    match = re.fullmatch(r"(search|click)\[(.+)\]", action)
    if not match or not match[2].strip():
        return False
    if match[1] == "search":
        return bool(available["has_search_bar"])
    return match[2].lower() in {item.lower() for item in available["clickables"]}


def replay(rows, game, tasks, protocol, count, decode):
    summaries = []
    for episode, key in schedule(tasks, protocol["seed"], count):
        menu = Counter()
        lengths, outcomes = [], []
        for i in range(8):
            initial = obs = game.reset(tasks[key])
            history = []
            while True:
                row = next(rows)
                require((row["event"], row["task"], row["episode"], row["trajectory"]) ==
                        ("step", key, episode, i), "schedule")
                choices = sorted(game.state.admissible_commands)
                q = question(game, initial, history, obs, choices, protocol["react"])
                require(q == row["prompt"] and obs == row["anchor"], "context")
                action, valid = project(game, decode(row["response_ids"]), choices)
                if "win_reward" in protocol:
                    require(row["format_valid"] == valid, "format penalty")
                require(action == row["action"], "parsed action")
                if protocol.get("webshop"):
                    listed = offered(action, game.available)
                    menu[f"format_{int(valid)}_offered_{int(listed)}"] += 1
                history.append((obs, action))
                obs, won, done, info = game.step(action)
                if protocol.get("webshop"):
                    require(info["task_score"] == row["task_score"] and
                            info["terminal"] == row["terminal"], "shopping reward")
                require((obs, won, done) == (row["observation"], row["won"], row["done"]), "transition")
                if done:
                    lengths.append(len(history))
                    outcomes.append(int(won))
                    break
        update = next(rows)
        require(update["event"] == "update" and update["outcomes"] == outcomes, "reward")
        summaries.append(dict(task=key, lengths=lengths, outcomes=outcomes))
        if protocol.get("webshop"):
            require(sum(menu.values()) == sum(lengths), "menu coverage")
            summaries[-1]["menu"] = dict(menu)
            print("menu", episode, dict(menu), flush=True)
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
    if manifest["protocol"].get("webshop"):
        from .shop_game import training
        tasks, game, digest = training(args.root)
        require(digest == manifest["protocol"]["inventory"], "inventory")
    else:
        tasks, game = games(args.root)["train"], Game()
    try:
        with events.open() as stream:
            episodes = replay(map(json.loads, stream), game, tasks,
                              manifest["protocol"], manifest["index"],
                              lambda ids: tok.decode(ids, skip_special_tokens=True))
        with args.output.open("x") as dest:
            json.dump(dict(totals=totals, episodes=episodes), dest)
    finally:
        game.close()


if __name__ == "__main__":
    main()
