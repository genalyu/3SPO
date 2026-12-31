"""Deterministic ALFWorld text adapter and training-only replay checks."""
import argparse
import json
from pathlib import Path

from .core import restore


def games(root):
    """Return solvable games grouped by official split and relative path."""
    splits = {s: {} for s in ("train", "valid_seen", "valid_unseen")}
    for path in sorted(Path(root).rglob("game.tw-pddl")):
        match = [s for s in splits if s in path.relative_to(root).parts]
        if len(match) != 1:
            continue
        split, = match
        parts = path.relative_to(root).parts
        key = "/".join(parts[parts.index(split) + 1:-1])
        if "movable" in key or "Sliced" in key:
            continue
        if not json.loads(path.read_text())["solvable"]:
            continue
        if key in splits[split]:
            raise ValueError(f"Duplicate game: {split}/{key}")
        splits[split][key] = path
    return splits


class Game:
    def __init__(self, limit=50):
        self.limit = limit
        self.env = None
        self.task = None

    def close(self):
        if self.env is not None:
            self.env.close()
            self.env = None

    def reset(self, task):
        if self.env is None or task != self.task:
            import textworld
            from alfworld.agents.environment.alfred_tw_env import AlfredDemangler
            self.close()
            infos = textworld.EnvInfos(won=True, admissible_commands=True)
            self.env = textworld.start(str(task), infos, wrappers=[AlfredDemangler])
            self.task = task
        self.state = self.env.reset()
        self.steps = 0
        self.done = False
        return self.state.feedback

    def step(self, action):
        if self.done:
            raise RuntimeError("Cannot step a completed game")
        self.state, _, terminal = self.env.step(action)
        self.steps += 1
        self.done = bool(terminal or self.steps >= self.limit)
        return self.state.feedback, int(self.state.won), self.done, {}


def check(game, task, depth=8):
    observations = [game.reset(task)]
    actions = []
    for i in range(depth):
        choices = sorted(game.state.admissible_commands)
        if not choices:
            raise RuntimeError("No admissible actions")
        actions.append(choices[i % len(choices)])
        obs, won, done, _ = game.step(actions[-1])
        observations.append(obs)
        expected = sorted(game.state.admissible_commands)
        restore(game, task, actions, observations)
        if (game.done, int(game.state.won), sorted(game.state.admissible_commands)) != (done, won, expected):
            raise ValueError("Replay outcome mismatch")
        if done:
            break
    return actions


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    splits = games(args.root)
    counts = {s: len(tasks) for s, tasks in splits.items()}
    print(counts, flush=True)
    if not all(counts.values()):
        raise ValueError("Missing split")
    env = Game()
    try:
        keys = list(splits["train"])
        records = {k: check(env, splits["train"][k]) for k in keys[::max(1, len(keys)//12)][:12]}
    finally:
        env.close()
    args.output.write_text(json.dumps({"splits": {s: list(v) for s,v in splits.items()},
                                       "replayed": records}, indent=2))
    print("replayed prefixes", sum(map(len, records.values())))


if __name__ == "__main__":
    main()
