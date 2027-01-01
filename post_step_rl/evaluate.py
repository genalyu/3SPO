"""Batched online evaluation with one complete JSON record per episode."""
import argparse
import json
import random
import re
from pathlib import Path

from .alfworld import Game, games


def prompt(initial, history, obs, choices, react=False):
    goal = initial.rsplit("Your task is to:", 1)[-1].strip()
    recent = history[-4:]
    context = "\n".join(f"Observation: {o}\nAction: {a}" for o, a in recent)
    instruction = "Choose an admissible action for the current step and present it within <action> </action> tags."
    if react:
        instruction = ("You should first reason step-by-step about the current situation. "
                       "This reasoning process MUST be enclosed within <think> </think> tags. "
                       "Once you've finished your reasoning, you should choose an admissible action "
                       "for current step and present it within <action> </action> tags.")
    return (
        f"You are an expert agent operating in the ALFRED Embodied Environment. Your task is to: {goal}\n"
        f"Prior to this step, you have already taken {len(history)} step(s). Below are the most recent "
        f"{len(recent)} observations and the corresponding actions you took:\n{context}\n"
        f"You are now at step {len(history)+1} and your current observation is:\n{obs}\n"
        f"Your admissible actions of the current situation are:\n[{', '.join(choices)}].\n"
        f"Now it\'s your turn to take an action. {instruction}"
    )


def action_matches(text):
    return re.findall(r"<action>\s*([^<>]+?)\s*</action>", text)


def parse(text, choices):
    matches = action_matches(text)
    return matches[0] if len(matches) == 1 and matches[0] in choices else None


def render(tokenizer, question, react=False):
    return tokenizer.apply_chat_template(
        [{"role": "user", "content": question}], tokenize=False,
        add_generation_prompt=True, enable_thinking=react,
    )


def checkpoint_source(path):
    """Resolve an unchanged model within the same run, never across runs."""
    path = Path(path)
    marker = path / "complete.json"
    if not marker.is_file():
        return path
    meta = json.loads(marker.read_text())
    if "source_step" not in meta:
        return path
    step = meta["source_step"]
    if type(step) is not int or not 0 < step < meta["index"]:
        raise ValueError("invalid source step")
    source = path.parent / f"step-{step}"
    parent = json.loads((source / "complete.json").read_text())
    if ("source_step" in parent or parent["index"] != step or
            any(parent[k] != meta[k] for k in ("version", "protocol"))):
        raise ValueError("checkpoint source mismatch")
    return source


def load_model(path):
    path = checkpoint_source(path)
    import torch
    from transformers import AutoTokenizer, Qwen3_5ForConditionalGeneration
    tok = AutoTokenizer.from_pretrained(path, local_files_only=True, padding_side="left")
    tok.truncation_side = "left"
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    model = Qwen3_5ForConditionalGeneration.from_pretrained(
        path, local_files_only=True, dtype=torch.bfloat16, device_map={"": torch.cuda.current_device()},
        attn_implementation="sdpa",
    ).eval()
    return tok, model


def generate(tok, model, questions, temp, react=False, *, max_prompt=2048):
    import torch
    enc = tok([render(tok, q, react) for q in questions], return_tensors="pt", padding=True,
              truncation=True, max_length=max_prompt, add_special_tokens=False,
              return_token_type_ids=False).to(model.device)
    with torch.inference_mode():
        tokens = model.generate(**enc, max_new_tokens=512, do_sample=True, temperature=temp,
                                top_p=1., top_k=0, pad_token_id=tok.pad_token_id)
    sampled = tokens[:, enc.input_ids.size(1):]
    return zip(tok.batch_decode(sampled, skip_special_tokens=True),
               enc.attention_mask.sum(1).tolist(), sampled.ne(tok.pad_token_id).sum(1).tolist())


def evaluate(tasks, generate_batch, output, batch_size, seed, split, react=False, no_native_thinking=False, rank=0, world=1):
    pending = iter(tasks)
    active = []
    try:
        while True:
            while len(active) < batch_size:
                entry = next(pending, None)
                if entry is None:
                    break
                key, task = entry
                game = Game()
                obs = game.reset(task)
                active.append(dict(game=game, key=key, initial=obs, obs=obs, history=[], steps=[]))
            if not active:
                break
            choices = [sorted(x["game"].state.admissible_commands) for x in active]
            questions = [prompt(x["initial"], x["history"], x["obs"], c, react) for x, c in zip(active, choices)]
            answers = list(generate_batch(questions))
            if len(answers) != len(active):
                raise ValueError("Generation batch size mismatch")
            remaining = []
            for x, allowed, q, (answer, n, m) in zip(active, choices, questions, answers):
                action = parse(answer, allowed)
                executed = action or "invalid action"
                x["history"].append((x["obs"], executed))
                obs, won, done, _ = x["game"].step(executed)
                x["steps"].append(dict(prompt=q, answer=answer, action=action, executed=executed, prompt_tokens=n,
                                       generation_tokens=m, observation=obs, won=won, done=done))
                x["obs"] = obs
                if done:
                    output.write(json.dumps(dict(task=x["key"], seed=seed, split=split, success=won,
                                                 rank=rank, world=world, sampling_seed=seed+rank,
                                                 react=react, native_thinking=react and not no_native_thinking,
                                                 steps=x["steps"])) + "\n")
                    output.flush()
                    x["game"].close()
                else:
                    remaining.append(x)
            active = remaining
    finally:
        for x in active:
            x["game"].close()


def main():
    import torch
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("model", type=Path)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--split", choices=("train", "valid_seen", "valid_unseen"), required=True)
    p.add_argument("--seed", type=int, required=True)
    p.add_argument("--batch", type=int, default=8)
    p.add_argument("--limit", type=int)
    p.add_argument("--rank", type=int, default=0)
    p.add_argument("--world", type=int, default=1)
    p.add_argument("--react", action="store_true")
    p.add_argument("--no-native-thinking", action="store_true")
    args = p.parse_args()
    if args.no_native_thinking and not args.react:
        p.error("--no-native-thinking requires --react")
    if not 0 <= args.rank < args.world or args.batch <= 0:
        p.error("Invalid sharding or batch size")
    if args.limit is not None and (args.split != "train" or args.limit < 1):
        p.error("Only training smoke checks may use a positive limit")
    random.seed(args.seed + args.rank)
    torch.manual_seed(args.seed + args.rank)
    tasks = list(games(args.root)[args.split].items())[:args.limit][args.rank::args.world]
    if not tasks:
        raise ValueError("Empty task shard")
    tok, model = load_model(args.model)
    print("loaded", len(tasks), flush=True)
    with args.output.open("x") as f:
        evaluate(tasks, lambda q: generate(tok, model, q, .4, args.react and not args.no_native_thinking),
                 f, args.batch, args.seed, args.split, args.react, args.no_native_thinking, args.rank, args.world)
    rows = [json.loads(line) for line in args.output.read_text().splitlines()]
    assert len(rows) == len(tasks) and {r["task"] for r in rows} == set(dict(tasks))
    print("episodes", len(rows), "steps", sum(len(r["steps"]) for r in rows),
          "invalid", sum(s["action"] is None for r in rows for s in r["steps"]), flush=True)


if __name__ == "__main__":
    main()
