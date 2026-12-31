"""Batched WebShop evaluation with one catalog and isolated browser sessions."""
import argparse
import json
from pathlib import Path

from .shop import Session, create, indices, inventory


def format_page(obs, task):
    parts = obs.split(" [SEP] ")
    if task not in parts:
        return obs
    return " [SEP] ".join(repr_part(p) for p in parts[parts.index(task)+1:])


def repr_part(text):
    return "'" + text + "'"


def prompt(task, page, history, available, templates):
    actions = ["search[<your query>]"] if available["has_search_bar"] else []
    actions.extend(f"click[{x}]" for x in available["clickables"])
    recent = history[-2:]
    context = chr(10).join(f"[Observation {i}: '{o}', Action {i}: '{a}']"
                           for i, (o, a) in enumerate(recent, len(history)-len(recent)+1))
    return templates[int(bool(history))].format(
        task_description=task, current_observation=page,
        available_actions=chr(10).join(f"'{s}'," for s in actions),
        action_history=context, history_length=len(recent), step_count=len(history),
        current_step=len(history)+1)


def episodes(sessions, tasks, generate, project, templates):
    todo = iter(tasks)
    active = {}
    while True:
        for i, session in enumerate(sessions):
            if i in active:
                continue
            task = next(todo, None)
            if task is None:
                break
            obs = session.reset(task)
            parts = obs.split(" [SEP] ")
            if len(parts) < 3 or parts[1] != "Instruction:":
                raise ValueError("unexpected instruction layout")
            active[i] = dict(task=task, instruction=parts[2], steps=[], initial=obs)
        if not active:
            return
        batch = []
        for i, row in active.items():
            session = sessions[i]
            steps = row["steps"]
            page = format_page(steps[-1]["obs"] if steps else row["initial"], row["instruction"])
            history = [(s["page"], s["action"]) for s in steps]
            available = session.env.get_available_actions()
            q = prompt(row["instruction"], page, history, available, templates)
            batch.append((i, q, page))
        results = list(generate([q for _, q, _ in batch]))
        if len(results) != len(batch):
            raise ValueError("short batch")
        actions, valid = project([r[0] for r in results])
        if len(actions) != len(batch) or len(valid) != len(batch):
            raise ValueError("short projection")
        for (i, q, page), (answer, p, g), action, ok in zip(batch, results, actions, valid):
            obs, won, done, info = sessions[i].step(action)
            row = active[i]
            row["steps"].append(dict(prompt=q, page=page, answer=answer, action=action,
                                     format_valid=bool(ok), obs=obs, prompt_tokens=p,
                                     generation_tokens=g, **info))
            if done:
                row.update(score=info["task_score"], success=won)
                del active[i]
                yield row


def summarize(rows, expected):
    seen = set()
    score = wins = steps = invalid = tokens = 0
    for row in rows:
        key = row["task"]
        if key in seen or not 1 <= len(row["steps"]) <= 30:
            raise ValueError("duplicate task or invalid length")
        seen.add(key)
        for j, step in enumerate(row["steps"], 1):
            last = j == len(row["steps"])
            value = step["task_score"]
            if (not 0 <= value <= 1 or (value and not step["terminal"]) or
                    last != (step["terminal"] or j == 30)):
                raise ValueError("bad terminal transition")
            p, g = step["prompt_tokens"], step["generation_tokens"]
            if not (1 <= p <= 4096 and 1 <= g <= 512):
                raise ValueError("token bounds")
            steps += 1
            tokens += p + g
            invalid += not step["format_valid"]
        if row["score"] != value or row["success"] != int(value == 1):
            raise ValueError("score mismatch")
        score += value
        wins += row["success"]
    if not seen or seen != set(expected):
        raise ValueError("incomplete task set")
    return dict(n=len(seen), wins=wins, score=score/len(seen), success=wins/len(seen),
                steps=steps, invalid_format=invalid, tokens=tokens)


def main():
    import torch
    from .evaluate import generate, load_model
    from .shop_prompt import WEBSHOP_TEMPLATE_NO_HIS, WEBSHOP_TEMPLATE
    from .shop_projection import webshop_projection
    from web_agent_site.envs import WebAgentTextEnv
    p = argparse.ArgumentParser()
    p.add_argument("model", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--seed", required=True, type=int)
    p.add_argument("--batch", type=int, default=8)
    p.add_argument("--rank", type=int, default=0)
    p.add_argument("--world", type=int, default=1)
    args = p.parse_args()
    tasks = indices("test", args.seed, args.rank, args.world)
    if not tasks or args.batch < 1:
        p.error("empty batch or shard")
    args.output.mkdir(parents=True, exist_ok=False)
    base = create()
    manifest = inventory(base.server.goals)
    (args.output/"inventory.json").write_text(json.dumps(manifest))
    sessions = [Session(WebAgentTextEnv(server=base.server, seed=42, observation_mode="text",
                                        session_prefix=f"worker{i}_"), manifest["sha256"], "test")
                for i in range(args.batch)]
    torch.manual_seed(args.seed + args.rank)
    tok, model = load_model(args.model)
    path = args.output/"episodes.jsonl"
    with path.open("x") as stream:
        for row in episodes(sessions, tasks, lambda q: generate(tok, model, q, .4, False, max_prompt=4096),
                            webshop_projection, (WEBSHOP_TEMPLATE_NO_HIS, WEBSHOP_TEMPLATE)):
            row.update(seed=args.seed, rank=args.rank, world=args.world, inventory=manifest["sha256"])
            stream.write(json.dumps(row, allow_nan=False) + chr(10))
            stream.flush()
    with path.open() as stream:
        report = summarize(map(json.loads, stream), tasks)
    (args.output/"metrics.json").write_text(json.dumps(report))
    print("evaluated", report["n"], report["wins"], report["score"], flush=True)


if __name__ == "__main__":
    main()
