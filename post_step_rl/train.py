"""Online ALFWorld training with explicit episode boundaries and auditable checkpoints."""

import argparse
import json
import random
import time
from pathlib import Path

import torch

from .alfworld import Game, games
from .ledger import canonical_protocol
from .variants import options, from_args
from .evaluate import load_model, checkpoint_source
from .policy import Policy
from .master import MasterAdamW
from .search import search


class Recorder(Policy):
    def synchronize(self):
        torch.cuda.synchronize(self.actor.device)

    def sample(self, question, n):
        group = super().sample(question, n)
        self.latest = group
        return group


def get_args():
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("base", type=Path)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--seed", type=int, required=True)
    p.add_argument("--episodes", type=int, required=True)
    p.add_argument("--save-at", nargs="+", type=int, default=[])
    p.add_argument("--save-every", type=int, required=True)
    p.add_argument("--mode", choices=["immediate", "delayed", "batch", "grpo", "hgpo"], required=True)
    p.add_argument("--leaf-cap", type=int)
    p.add_argument("--no-backtrack", action="store_true")
    p.add_argument("--penalize-unexecutable", action="store_true",
                   help="use ALFWorld parsing or WebShop menu membership instead of markup for trajectory penalties")
    p.add_argument("--protect-winners", action="store_true",
                   help="zero negative policy advantages on observed winning draws")
    p.add_argument("--winning-path", action="store_true",
                   help="only update decision groups ancestral to a visited win")
    p.add_argument("--require-win", action="store_true",
                   help="withhold batch update when no completed path succeeded")
    p.add_argument("--cap-repeat", action="store_true",
                   help="Cap nonterminal immediate repetitions at alternative mean during learning")
    p.add_argument("--menu-floor", action="store_true",
                   help="use parent menu membership for the WebShop invalid reward floor")
    p.add_argument("--floor-invalid", action="store_true",
                   help="Give invalid draws the group minimum for policy updates only")
    p.add_argument("--unique-branches", action="store_true",
                   help="Expand identical siblings once, retaining every sampled response for learning")
    p.add_argument("--uniform", action="store_true")
    p.add_argument("--react", action="store_true")
    p.add_argument("--resume", type=Path)
    p.add_argument("--max-groups", type=int, required=True)
    p.add_argument("--learning-rate", type=float, default=1e-6)
    p.add_argument("--fp32-master", action="store_true")
    p.add_argument("--parallel-trajectories", action="store_true")
    p.add_argument("--reference-device", type=int, default=0)
    options(p)
    p.add_argument("--no-native-thinking", action="store_true")
    p.add_argument("--task-statistics", action="store_true",
                   help="Ablation only: isolate observation statistics by training task")
    p.add_argument("--webshop", action="store_true")
    p.add_argument("--branch-workers", type=int, default=0, choices=range(8))
    args = p.parse_args()
    if any(i <= 0 or i > args.episodes for i in args.save_at):
        p.error("checkpoint index outside schedule")
    if args.menu_floor and not (args.webshop and args.floor_invalid):
        p.error("menu-floor needs webshop and floor-invalid")
    if args.protect_winners and not args.winning_path:
        p.error("protect-winners needs winning-path")
    if args.winning_path and not args.require_win:
        p.error("winning-path needs require-win")
    if args.require_win and (args.mode != "batch" or args.webshop):
        p.error("require-win needs ALFWorld batch mode")
    if args.penalize_unexecutable and args.mode not in ("grpo", "hgpo"):
        p.error("executable penalty requires GRPO or HGPO")
    if args.branch_workers and (args.webshop or args.mode in ("grpo", "hgpo")):
        p.error("branch workers require ALFWorld search")
    if args.webshop and args.react:
        p.error("WebShop uses its own templates and projection")
    if args.task_statistics and args.mode in ("grpo", "hgpo"):
        p.error("trajectory methods have no state statistics")
    if args.no_native_thinking and not args.react:
        p.error("--no-native-thinking requires --react")
    if min(args.episodes, args.save_every, args.max_groups, args.learning_rate) <= 0:
        p.error("Positive training budgets and learning rate required")
    if args.mode in ("grpo", "hgpo") and (args.leaf_cap or args.no_backtrack or args.uniform or args.unique_branches or args.guard_closed or args.floor_invalid or args.cap_repeat):
        p.error("search switches are inapplicable to trajectory training")
    if args.parallel_trajectories and args.mode not in ("grpo", "hgpo"):
        p.error("parallel trajectories require GRPO or HGPO")
    return args


def schedule(keys, seed, episodes):
    rng = random.Random(seed)
    ordered = sorted(keys)
    if not ordered:
        raise ValueError("missing training data")
    for i in range(episodes):
        if i % len(ordered) == 0:
            rng.shuffle(ordered)
        yield i, ordered[i % len(ordered)]


def save(policy, table, directory, index, protocol):
    started = time.monotonic()
    directory.mkdir()
    base = getattr(policy, "_saved_version", None)
    link = {}
    if (base and base[0] == directory.parent and base[1] == policy.version
            and base[2] < index and base[3] == protocol):
        link["source_step"] = base[2]
        optimizer = None
    else:
        policy.actor.save_pretrained(directory)
        policy.tok.save_pretrained(directory)
        optimizer = (policy.opt.save_parts(directory) if isinstance(policy.opt, MasterAdamW)
                     else policy.opt.state_dict())
    state = dict(index=index, version=policy.version, tokens=policy.tokens,
                 count=dict(table.count), win=dict(table.win), protocol=protocol,
                 cpu=torch.get_rng_state(), cuda=torch.cuda.get_rng_state(),
                 random=random.getstate(), optimizer=optimizer, **link)
    torch.save(state, directory / "training.pt")
    (directory / "complete.json").write_text(json.dumps(
        dict(index=index, version=policy.version, tokens=policy.tokens, protocol=protocol, **link)))
    if not link and directory.name == f"step-{index}":
        policy._saved_version = (directory.parent, policy.version, index, dict(protocol))
    print("checkpoint", index, "write_seconds", round(time.monotonic()-started, 3), flush=True)


def resume(policy, table, directory, protocol):
    if not (directory / "complete.json").is_file():
        raise ValueError("incomplete checkpoint")
    state = torch.load(directory / "training.pt", weights_only=True, map_location="cpu")
    manifest = json.loads((directory / "complete.json").read_text())
    if any(manifest[k] != state[k] for k in ("index", "tokens", "version", "protocol")):
        raise ValueError("checkpoint manifest mismatch")
    if canonical_protocol(state["protocol"]) != canonical_protocol(protocol):
        raise ValueError("checkpoint settings mismatch")
    if state.get("source_step") != manifest.get("source_step"):
        raise ValueError("checkpoint source mismatch")
    if "source_step" in manifest:
        directory = checkpoint_source(directory)
        saved = torch.load(directory / "training.pt", weights_only=True, map_location="cpu")
        if (saved["index"] != manifest["source_step"] or saved["version"] != state["version"]
                or saved["protocol"] != state["protocol"] or state["optimizer"] is not None):
            raise ValueError("optimizer source mismatch")
        state["optimizer"] = saved["optimizer"]
    if "parts" in state["optimizer"]:
        policy.opt.load_parts(directory, state["optimizer"])
    else:
        policy.opt.load_state_dict(state["optimizer"])
    policy.version = state["version"]
    policy.tokens = state["tokens"]
    table.count.update(state["count"])
    table.win.update(state["win"])
    torch.set_rng_state(state["cpu"])
    torch.cuda.set_rng_state(state["cuda"])
    random.setstate(state["random"])
    return state["index"]


def main():
    args = get_args()
    protocol = {k: v for k, v in vars(args).items() if k not in
                ("root", "base", "output", "resume", "episodes", "save_every", "save_at")}
    if not args.branch_workers:
        protocol.pop("branch_workers", None)
    protocol.pop("penalize_unexecutable", None)
    if not args.protect_winners:
        protocol.pop("protect_winners", None)
    if not args.winning_path:
        protocol.pop("winning_path", None)
    if not args.require_win:
        protocol.pop("require_win", None)
    if not args.cap_repeat:
        protocol.pop("cap_repeat", None)
    if not args.menu_floor:
        protocol.pop("menu_floor", None)
    if not args.floor_invalid:
        protocol.pop("floor_invalid", None)
    if not args.guard_closed:
        protocol.pop("guard_closed", None)
    if not args.unique_branches:
        protocol.pop("unique_branches", None)
    if not args.task_statistics:
        protocol.pop("task_statistics", None)
    if args.mode in ("grpo", "hgpo"):
        if not args.resume or json.loads((args.resume / "complete.json").read_text())["protocol"].get("exact_ties"):
            protocol["exact_ties"] = True
        protocol.update(win_reward=10., invalid_penalty=.1, validity=("menu" if args.webshop else "executable") if args.penalize_unexecutable else "format")
    if args.mode == "hgpo":
        protocol["hgpo_mode"] = "mean_norm" if args.webshop else "mean_std_norm"
    protocol["model_config"] = (args.base / "config.json").read_text()
    table = from_args(args)
    if args.webshop:
        from .shop_game import training
        tasks, game, protocol["inventory"] = training(args.root, args.parallel_trajectories)
    else:
        protocol.pop("webshop", None)
        tasks = games(args.root)["train"]
        if len(tasks) != 3553:
            raise ValueError("wrong training split")
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    args.output.mkdir(parents=True, exist_ok=False)
    (args.output / "protocol.json").write_text(json.dumps(protocol, sort_keys=True))
    tok, actor = load_model(args.resume or args.base)
    if not 0 <= args.reference_device < torch.cuda.device_count():
        raise ValueError("reference device is not visible")
    with torch.cuda.device(args.reference_device):
        _, reference = load_model(args.base)
    if reference.device.index != args.reference_device:
        raise RuntimeError("reference placement mismatch")
    optimizer = (MasterAdamW(actor.parameters(), args.learning_rate) if args.fp32_master else
                 torch.optim.AdamW(actor.parameters(), lr=args.learning_rate, weight_decay=0., foreach=False))
    policy = Recorder(tok, actor, reference, optimizer, react=args.react,
                      max_prompt=4096 if args.webshop else 2048,
                      no_native_thinking=args.no_native_thinking, reuse_scores=args.mode == "immediate")
    if args.webshop or args.reference_device != 0:
        from .policy import checkpoint_decoder
        checkpoint_decoder(actor)
    first = resume(policy, table, args.resume, protocol) if args.resume else 0
    if args.resume:
        (args.output / "previous.json").write_text((args.resume / "complete.json").read_text())
    if first >= args.episodes:
        raise ValueError("no new episodes")
    if not args.webshop:
        game = [Game() for _ in range(8)] if args.parallel_trajectories else Game()
    if args.branch_workers:
        from .branch_pool import BranchGame
        game = BranchGame(args.branch_workers)
    start = time.monotonic()
    try:
        with (args.output / "events.jsonl").open("x") as events:
            for index, key in schedule(tasks, args.seed, args.episodes):
                if index < first:
                    continue
                episode_start = time.monotonic()
                group_index = 0

                def record(event):
                    nonlocal group_index
                    if event["event"] in ("boundary", "update"):
                        policy.synchronize()
                        event["episode_seconds"] = time.monotonic() - episode_start
                    event.update(task=key, episode=index, tokens=event.get("tokens", policy.tokens),
                                 elapsed=time.monotonic() - start)
                    if event["event"] in ("group", "failed_update"):
                        g = policy.latest
                        event.update(group=group_index,
                                     prompt_length=g.ids.shape[1]-g.mask.shape[1],
                                     lengths=g.mask.sum(1).tolist(),
                                     behavior_lp=g.behavior.masked_select(g.mask).tolist(),
                                     reference_lp=g.reference.masked_select(g.mask).tolist(),
                                     response_ids=g.ids[:, -g.mask.shape[1]:].masked_select(g.mask).tolist())
                    if event["event"] == "group":
                        group_index += 1
                        if group_index % 25 == 0:
                            print("progress", index+1, group_index, policy.version,
                                  int(event["elapsed"]), flush=True)
                    events.write(json.dumps(event, allow_nan=False) + "\n")
                    events.flush()
                if args.mode in ("grpo", "hgpo"):
                    from .grpo import train_group
                    wins = train_group(game, tasks[key], policy, record, method=args.mode,
                                       penalize_unexecutable=args.penalize_unexecutable,
                                       exact_ties=protocol.get("exact_ties", False))
                    print("trajectory", index+1, policy.version, wins, flush=True)
                    if index+1 in args.save_at or (index+1) % args.save_every == 0 or index+1 == args.episodes:
                        save(policy, table, args.output / f"step-{index+1}", index+1, protocol)
                    continue
                from .replay import GateAudit
                observed = GateAudit(table)
                observed.begin(key)
                stats, stack, pending = search(
                    game, tasks[key], observed, policy, record, max_groups=args.max_groups,
                    max_outcomes=args.leaf_cap, mode=args.mode, backtrack=not args.no_backtrack,
                    adaptive=not args.uniform, react=args.react,
                    task_key=key if args.task_statistics else None, unique_branches=args.unique_branches,
                    floor_invalid=args.floor_invalid, menu_floor=args.menu_floor, cap_repeat=args.cap_repeat, require_win=args.require_win,
                    winning_path=args.winning_path, protect_winners=args.protect_winners)
                if observed.summary["observed_closed"] != stats["pruned"]:
                    raise ValueError("gate accounting mismatch")
                record(dict(event="boundary", stats=stats, pending=len(pending),
                            episode_gates=dict(observed.summary),
                            frontier=len(stack), version=policy.version))
                if stack or pending:
                    raise RuntimeError("group cutoff interrupted episode; do not score as complete")
                print("episode", index+1, "groups", group_index, "updates", policy.version,
                      "tokens", policy.tokens, "wins", stats["wins"], "outcomes", stats["outcomes"],
                      "pruned", stats["pruned"], "prior_only", observed.summary["only_other_history"],
                      "local_open", observed.summary["would_open_local"], flush=True)
                if index+1 in args.save_at or (index+1) % args.save_every == 0 or index+1 == args.episodes:
                    save(policy, table, args.output / f"step-{index+1}", index+1, protocol)
    finally:
        for env in (game if isinstance(game, list) else [game]):
            if args.branch_workers:
                env.shutdown()
            env.close()


if __name__ == "__main__":
    main()
