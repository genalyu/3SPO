"""Run both ALFWorld validation splits on independent GPUs, then replay all actions."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor


def plan(models, seeds, devices):
    if not models or devices < len(models) or devices % len(models):
        raise ValueError("assign equal numbers of devices to models")
    if len(set(seeds)) != len(seeds) or not seeds:
        raise ValueError("distinct seeds required")
    world = devices // len(models)
    return [(i*world+rank, model, seed, split, rank, world)
            for seed in seeds for split in ("valid_seen", "valid_unseen")
            for i, model in enumerate(models) for rank in range(world)]


def main():
    import torch
    p = argparse.ArgumentParser()
    p.add_argument("tasks", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("models", type=Path, nargs="+")
    p.add_argument("--seeds", nargs="+", type=int, required=True)
    p.add_argument("--batch", type=int, default=8)
    args = p.parse_args()
    if len({m.name for m in args.models}) != len(args.models):
        p.error("distinct model directory names required")
    devices = torch.cuda.device_count()
    jobs = plan(args.models, args.seeds, devices)
    args.output.mkdir(parents=True, exist_ok=False)
    (args.output / "plan.json").write_text(json.dumps(jobs, default=str))
    def run(device):
        for gpu, model, seed, split, rank, world in jobs:
            if gpu != device:
                continue
            dest = args.output / f"{model.name}-{seed}-{split}-{rank}.jsonl"
            with dest.with_suffix(".log").open("x") as log:
                subprocess.run([sys.executable, "-m", "post_step_rl.evaluate", args.tasks, model,
                                "--output", dest, "--split", split, "--seed", str(seed),
                                "--batch", str(args.batch), "--world", str(world), "--rank", str(rank),
                                "--react", "--no-native-thinking"], check=True, stdout=log,
                               stderr=subprocess.STDOUT, env=dict(os.environ, CUDA_VISIBLE_DEVICES=str(device_ids[gpu])))
            print("shard", gpu, seed, split, flush=True)
    visible = os.environ.get("CUDA_VISIBLE_DEVICES")
    device_ids = visible.split(",") if visible else list(range(devices))
    if len(device_ids) != devices:
        raise ValueError("ambiguous CUDA mapping")
    with ThreadPoolExecutor(devices) as pool:
        list(pool.map(run, range(devices)))
    for _, model, seed, split, rank, world in jobs:
        if rank:
            continue
        key = f"{model.name}-{seed}-{split}"
        paths = [args.output / f"{key}-{i}.jsonl" for i in range(world)]
        subprocess.run([sys.executable, "-m", "post_step_rl.audit", args.tasks, *paths,
                        "--output", args.output / f"{key}.json", "--split", split,
                        "--seed", str(seed), "--react", "--no-native-thinking"], check=True)
    (args.output / "complete.json").write_text(json.dumps({"shards": len(jobs)}))


if __name__ == "__main__":
    main()
