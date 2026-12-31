"""Paired training-only checks for generation format under a fixed response budget."""
import argparse
import json
import random
from pathlib import Path

import torch

from .alfworld import Game, games
from .evaluate import generate, load_model, parse, prompt


def questions(question):
    return (
        (question, True),
        (question + " Keep reasoning under 80 words. Give exactly one action now.", True),
        (question, False),
    )


def summarize(rows):
    return dict(n=len(rows), valid=sum(r["action"] is not None for r in rows),
                at_limit=sum(r["length"] == 512 for r in rows),
                reasoning_closed=sum("</think>" in r["text"] for r in rows),
                complete_tags=sum("<think>" in r["text"] and "</think>" in r["text"]
                                  for r in rows), generated=sum(r["length"] for r in rows))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("model", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--seed", type=int, required=True)
    args = p.parse_args()
    tasks = games(args.root)["train"]
    keys = random.Random(args.seed).sample(sorted(tasks), 64)
    tok, model = load_model(args.model)
    game = Game()
    items = []
    try:
        for key in keys:
            obs = game.reset(tasks[key])
            choices = sorted(game.state.admissible_commands)
            items.append((key, choices, questions(prompt(obs, [], obs, choices, react=True))))
    finally:
        game.close()
    args.output.mkdir()
    for temp in (.4, 1.):
        for mode in range(3):
            rows = []
            with (args.output / f"{temp}-{mode}.jsonl").open("x") as stream:
                for i in range(0, len(items), 8):
                    torch.manual_seed(args.seed+i)
                    batch = items[i:i+8]
                    texts = [q[mode][0] for _, _, q in batch]
                    samples = list(generate(tok, model, texts, temp, batch[0][2][mode][1]))
                    if len(samples) != len(batch):
                        raise ValueError("incomplete batch")
                    for (key, choices, q), (answer, n, m) in zip(batch, samples):
                        row = dict(task=key, prompt=q[mode][0], native=q[mode][1],
                                   choices=choices, text=answer, action=parse(answer, choices),
                                   length=m, prompt_length=n, seed=args.seed+i, temperature=temp)
                        stream.write(json.dumps(row)+"\n")
                        rows.append(row)
            print("probe", temp, mode, *summarize(rows).values(), flush=True)


if __name__ == "__main__":
    main()
