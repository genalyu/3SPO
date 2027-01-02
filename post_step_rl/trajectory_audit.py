"""Validate complete ALFWorld trajectory updates against checkpoint counters."""
import argparse
import json
import math
from pathlib import Path
import torch
from .grpo import advantages
from .hgpo import history_advantages
from .ledger import require


def audit(rows, final, previous=None, n=8):
    protocol = final["protocol"]
    shop = protocol.get("webshop", False)
    scaled = "win_reward" in protocol
    menu = protocol.get("validity") == "menu"
    require(not menu or (shop and scaled), "menu penalty protocol")
    executable = protocol.get("validity") == "executable"
    require(not executable or (scaled and not shop), "executable penalty protocol")
    if shop or scaled:
        require(protocol.get("win_reward") == 10 and protocol.get("invalid_penalty") == .1
                and (protocol.get("validity") == "format" or executable or menu), "reward protocol")
    method = protocol["mode"]
    mode = protocol.get("hgpo_mode", "mean_std_norm")
    if method == "hgpo":
        require(mode == ("mean_norm" if shop else "mean_std_norm"), "HGPO normalization")
    require(method in ("grpo", "hgpo"), "method")
    start = previous or dict(index=0, tokens=0, version=0, protocol=protocol)
    require(start["protocol"] == protocol, "protocol changed")
    episode, tokens, version = (start[k] for k in ("index", "tokens", "version"))
    totals = dict(prompt=0, generation=0, trajectories=0, wins=0, invalid=0,
                  interactions=0, updates=0)
    paths, invalid, outcomes = [], [], []
    task = None
    for row in rows:
        if task is None:
            task = row["task"]
            generated = 0
        require(task == row["task"] and episode == row["episode"], "task order")
        if row["event"] == "step":
            i = len(outcomes)
            require(i < n and row["trajectory"] == i and row["behavior"] == version, "trajectory")
            if len(paths) == i:
                paths.append([])
                invalid.append([])
                require(paths[0] == [] or row["anchor"] == paths[0][0], "reset")
            else:
                require(row["anchor"] == last, "observation")
            paths[i].append(row["anchor"])
            if scaled:
                require(type(row["format_valid"]) is bool, "format")
            if menu:
                require(type(row["menu_valid"]) is bool, "menu validity")
            invalid[i].append(not row["menu_valid"] if menu else not row["format_valid"] if scaled and not executable else row["action"] == "invalid action")
            if shop:
                score = row["task_score"]
                require(0 <= score <= 1 and (not score or row["terminal"]) and
                        row["won"] == int(score == 1) and
                        row["done"] == (row["terminal"] or row["step"] == 30), "shopping score")
            require(row["step"] == len(paths[i]) <= (30 if shop else 50), "step order")
            last = row["observation"]
            p, g = row["prompt_length"], len(row["response_ids"])
            require(1 <= p <= (4096 if shop else 2048) and 1 <= g <= 512, "length")
            for k in ("behavior_lp", "reference_lp"):
                require(len(row[k]) == g and all(math.isfinite(x) for x in row[k]), k)
            tokens += p + g
            generated += g
            totals["prompt"] += p
            totals["generation"] += g
            totals["interactions"] += 1
            totals["invalid"] += invalid[i][-1]
            require(row["won"] in (0, 1) and (not row["won"] or row["done"]), "success")
            if row["done"]:
                outcomes.append(row["won"])
        elif row["event"] == "update":
            require(row["method"] == method and len(outcomes) == n and
                    outcomes == row["outcomes"] and list(map(len, paths)) == row["lengths"]
                    and row["generation"] == generated, "incomplete group")
            rewards = [protocol.get("win_reward", 1.) * x for x in outcomes]
            exact = protocol.get("exact_ties", False)
            require(type(exact) is bool, "tie protocol")
            expected = (advantages(rewards, invalid, exact_ties=exact) if method == "grpo" else
                        history_advantages(paths, rewards, invalid, mode=mode, exact_ties=exact))
            for k, value in zip(("scores", "advantages"), expected):
                actual = torch.tensor(row[k], dtype=torch.float32)
                require(actual.shape == value.shape and torch.allclose(actual, value, atol=1e-6), k)
            version += 1
            require(row["version"] == version, "optimizer step")
            episode += 1
            totals["updates"] += 1
            totals["trajectories"] += n
            totals["wins"] += sum(outcomes)
            paths, invalid, outcomes = [], [], []
            task = None
        else:
            raise ValueError("unknown event")
        require(tokens == row["tokens"], "token counter")
    require(task is None and totals["updates"] and (episode, tokens, version) ==
            tuple(final[k] for k in ("index", "tokens", "version")), "checkpoint")
    return totals


def audit_runs(checkpoints, expected_tasks, n=8):
    """Verify the full trajectory history at each linked checkpoint."""
    from collections import Counter
    totals = Counter()
    previous = None
    tasks = []
    solved = 0
    for marker in checkpoints:
        run = marker.parent.parent
        final = json.loads(marker.read_text())
        require(marker.parent.name == f"step-{final['index']}", "checkpoint path")
        require(json.loads((run/"protocol.json").read_text()) == final["protocol"], "run protocol")
        parent = run/"previous.json"
        require(parent.exists() == (previous is not None), "parent presence")
        if previous is not None:
            require(json.loads(parent.read_text()) == previous, "parent manifest")

        def stream():
            nonlocal solved
            with (run/"events.jsonl").open() as src:
                for line in src:
                    row = json.loads(line)
                    yield row
                    if row["event"] == "update":
                        tasks.append(row["task"])
                        solved += int(any(row["outcomes"]))
                        if row["episode"]+1 == final["index"]:
                            return

        totals.update(audit(stream(),final,previous,n))
        previous = final
    require(tasks and tasks == list(expected_tasks), "different training task sequence")
    return dict(totals, solved=solved, episodes=len(tasks))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("events", type=Path)
    p.add_argument("manifest", type=Path)
    p.add_argument("--previous", type=Path)
    args = p.parse_args()
    with args.events.open() as stream:
        print(json.dumps(audit(map(json.loads, stream), json.loads(args.manifest.read_text()),
                               json.loads(args.previous.read_text()) if args.previous else None)))
