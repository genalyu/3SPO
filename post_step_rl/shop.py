"""One fixed WebShop task inventory, independent of sampler and policy seeds."""
import hashlib
import json
import random
from pathlib import Path


def inventory(goals):
    if len(goals) != 12087:
        raise ValueError("expected full human instruction set")
    keys, texts = [], []
    for goal in goals:
        text = " ".join(goal["instruction_text"].casefold().split())
        if not text:
            raise ValueError("empty instruction")
        texts.append(text)
        identity = json.dumps([text, goal["asin"]], ensure_ascii=False)
        keys.append(hashlib.sha256(identity.encode()).hexdigest())
    digest = hashlib.sha256("".join(keys).encode()).hexdigest()
    return dict(sha256=digest, test=keys[:500], train=keys[500:],
                shared_texts=len(set(texts[:500]) & set(texts[500:])),
                shared_keys=len(set(keys[:500]) & set(keys[500:])))


def indices(split, seed, rank=0, world=1):
    if not 0 <= rank < world or split not in ("train", "test"):
        raise ValueError("invalid partition")
    ordered = list(range(500)) if split == "test" else list(range(500, 12087))
    if split == "train":
        random.Random(seed).shuffle(ordered)
    return ordered[rank::world]


def catalog(base):
    data = Path(base).resolve().parent / "data"
    paths = (data / "items_shuffle.json", data / "items_ins_v2.json",
             data / "items_human_ins.json")
    for path in paths:
        if not path.is_file() or not path.stat().st_size:
            raise FileNotFoundError(path)
    return dict(file_path=str(paths[0]), attr_path=str(paths[1]))


def check_catalog(server):
    count = len(server.all_products)
    blank = getattr(server.search_engine, "blank_ids", [])
    if blank:
        from .shop_index import document
        actual = [p["asin"] for p in server.all_products if not document(p)["contents"].strip()]
        if blank != actual:
            raise ValueError("unexpected omitted documents")
    if count <= 100000 or server.search_engine.num_docs + len(blank) != count:
        raise ValueError("incomplete or mismatched product index")
    return inventory(server.goals)


def create():
    # The upstream constructor seeds Python, NumPy and torch globally.
    import numpy as np
    import torch
    from web_agent_site.envs import WebAgentTextEnv
    from web_agent_site.utils import BASE_DIR
    paths = catalog(BASE_DIR)
    py, numpy = random.getstate(), np.random.get_state()
    try:
        with torch.random.fork_rng():
            env = WebAgentTextEnv(seed=42, human_goals=True, observation_mode="text", **paths)
            check_catalog(env.server)
            return env
    finally:
        random.setstate(py)
        np.random.set_state(numpy)


class Session:
    def __init__(self, env, expected, split):
        self.env = env
        if inventory(env.server.goals)["sha256"] != expected:
            raise ValueError("changed instruction order or identity")
        self.allowed = set(indices(split, 0))
        self.done = True

    def reset(self, index):
        if type(index) is not int or index not in self.allowed:
            raise ValueError("index outside split")
        env = self.env
        # A recycled session can retain terminal flags and purchase options.
        env.server.user_sessions.pop((env.session_prefix or "") + str(index), None)
        obs, _ = env.reset(session=index)
        if env.server.user_sessions[env.session]["goal"] is not env.server.goals[index]:
            raise ValueError("session goal mismatch")
        self.done, self.steps = False, 0
        return obs

    def step(self, action):
        if self.done:
            raise ValueError("inactive episode")
        obs, score, terminal, _ = self.env.step(action)
        if not 0 <= score <= 1 or (score and not terminal):
            raise ValueError("unexpected WebShop score")
        self.steps += 1
        self.done = bool(terminal or self.steps == 30)
        return obs, int(score == 1), self.done, dict(task_score=float(score), terminal=bool(terminal))
