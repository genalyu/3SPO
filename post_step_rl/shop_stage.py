"""Stage audited text-only environment files and verify a training session."""
import base64
import concurrent.futures
import hashlib
import json
from pathlib import Path
import sys
import requests

REV = "f5fd690b6d79b27e7f33fdba38c326ed990a1f92"
FILES = {
    "agent_system/environments/env_package/webshop/projection.py": "63a84176639c632427684f8689d23e5ee565798f",
    "web_agent_site/engine/engine.py": "065ae7caac92624b91d744083bb38daf2f38c22c",
    "web_agent_site/engine/goal.py": "09ad26819db8b90ec09be24fa542c2fd387e725d",
    "web_agent_site/engine/normalize.py": "e1305696a2f377d40234e07e03d995fd172a0547",
    "web_agent_site/envs/web_agent_text_env.py": "fa1050d3174c1a9c7a16ece8ed183ef1340f5650",
    "web_agent_site/templates/attributes_page.html": "68ec6b98edbf1880dc13e5b9b30f4c657f21cfc2",
    "web_agent_site/templates/description_page.html": "5fd598e613abee0f3940e79c016dc9fbfa9cd4f7",
    "web_agent_site/templates/done_page.html": "4803dc89764961be11de208c0ad4de6281aca89e",
    "web_agent_site/templates/features_page.html": "4baab1047c07be55f98b8598f02226d3fd2275b1",
    "web_agent_site/templates/item_page.html": "a4b4bb3f758d76545d0e66829620be7f0886503a",
    "web_agent_site/templates/results_page.html": "03373f57a95f2da4528f39ddd2175c8bf0b485d3",
    "web_agent_site/templates/review_page.html": "805842909c2edb1ffc8db54ed1258bc62415c981",
    "web_agent_site/templates/search_page.html": "f834614a4f66e9bc830e94d91c992ca0189d6905",
    "web_agent_site/utils.py": "f1d7447678ab1d663b6a55fbeac701f37ecef129",
    "agent_system/environments/prompts/webshop.py": "8677ba0393c46406fab80e56da1d2832b72b7498",
    "post_step_rl/__init__.py": "6e5efe96b9d31fb288f6db5577043df14efab653",
    "post_step_rl/shop.py": "d08a413b35720a91588af7c0b40eb93f48625588",
    "post_step_rl/shop_eval.py": "283e0418636fc3b5f15643a20f1797daf6bada32",
    "post_step_rl/shop_lucene.py": "a24132f327c3084b08538d5cc8475f42a32342c8",
    "post_step_rl/shop_index.py": "df835b38b7b6e4983e176b1eb221afa27c02e846",
    "post_step_rl/evaluate.py": "f12778357654da0811eec447075802925ee43e45",
    "post_step_rl/alfworld.py": "b4ba5aa07ac4253c68635774db0359e5c5b38daf",
    "post_step_rl/core.py": "b520567a6457243c91f97c38153baab0dbd18389"
}
PREFIX = "agent_system/environments/env_package/webshop/webshop/"


def fetch(key):
    src = PREFIX + key if key.startswith("web_agent_site/") else key
    target = Path(key)
    if key.startswith("agent_system/"):
        target = Path("post_step_rl") / ("shop_projection.py" if key.endswith("projection.py") else "shop_prompt.py")
    for url in [f"https://raw.githubusercontent.com/genalyu/3SPO/{REV}/{src}",
                f"https://api.github.com/repos/genalyu/3SPO/contents/{src}?ref={REV}"] * 3:
        try:
            r = requests.get(url, timeout=30)
            r.raise_for_status()
            data = base64.b64decode(r.json()["content"]) if "api.github" in url else r.content
            if hashlib.sha1(b"blob %d" % len(data) + bytes([0]) + data).hexdigest() != FILES[key]:
                continue
            target.parent.mkdir(parents=True, exist_ok=True)
            if key.endswith("/engine/engine.py"):
                data = data.replace(b"from pyserini.search.lucene import", b"from post_step_rl.shop_lucene import")
                data = data.replace(b"import cleantext", b"# Unused cleantext import omitted")
            target.write_bytes(data)
            return
        except requests.RequestException:
            continue
    raise RuntimeError(key)


def stage():
    with concurrent.futures.ThreadPoolExecutor(4) as pool:
        list(pool.map(fetch, FILES))
    Path("web_agent_site/__init__.py").touch()
    Path("web_agent_site/envs/__init__.py").write_text("from .web_agent_text_env import WebAgentTextEnv\n")
    Path("revision").write_text(REV)


def smoke():
    from post_step_rl.shop import create, inventory, Session
    from post_step_rl.shop_projection import webshop_projection
    from post_step_rl.shop_prompt import WEBSHOP_TEMPLATE
    env = create()
    meta = inventory(env.server.goals)
    session = Session(env, meta["sha256"], "train")
    session.reset(500)
    env.get_available_actions()
    session.step("search[blue shirt]")
    ids = [k for k in env.get_available_actions()["clickables"] if len(k) == 10 and k.isalnum()]
    if not ids:
        raise ValueError("no product hits")
    session.step(f"click[{ids[0]}]")
    if "buy now" not in env.get_available_actions()["clickables"]:
        raise ValueError("item navigation failed")
    meta["probe"] = ids
    Path("inventory.json").write_text(json.dumps(meta))
    print("verified", len(meta["train"]), len(meta["test"]), len(ids), meta["shared_keys"])


if __name__ == "__main__":
    {"stage": stage, "smoke": smoke}[sys.argv[1]]()
