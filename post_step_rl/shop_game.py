"""Training-only WebShop adapter sharing the evaluator's prompt and projection."""
import json
from types import SimpleNamespace
from .shop import Session, create, inventory
from .shop_eval import prompt, format_page


class ShopGame:
    def __init__(self, session, project, templates):
        self.session, self.project, self.templates = session, project, templates

    def refresh(self):
        self.available = self.session.env.get_available_actions()
        self.state = SimpleNamespace(admissible_commands=self.available["clickables"] +
                                     (["search[<your query>]"] if self.available["has_search_bar"] else []))

    def reset(self, task):
        obs = self.session.reset(task)
        parts = obs.split(" [SEP] ")
        if len(parts) < 3 or parts[1] != "Instruction:":
            raise ValueError("unexpected instruction layout")
        self.task = parts[2]
        self.refresh()
        return obs

    def step(self, action):
        result = self.session.step(action)
        if not result[2]:
            self.refresh()
        return result

    def question(self, history, obs):
        previous = [(format_page(o, self.task), a) for o, a in history]
        return prompt(self.task, format_page(obs, self.task), previous, self.available, self.templates)

    def parse(self, text):
        actions, valid = self.project([text])
        return actions[0], bool(valid[0])

    def close(self):
        self.session.env.close()


def training(root, parallel=False):
    from .shop_prompt import WEBSHOP_TEMPLATE_NO_HIS, WEBSHOP_TEMPLATE
    from .shop_projection import webshop_projection
    env = create()
    manifest = inventory(env.server.goals)
    expected = json.loads((root/"inventory.json").read_text())
    if any(expected[k] != value for k, value in manifest.items()):
        raise ValueError("training inventory drift")
    def wrap(client):
        session = Session(client, manifest["sha256"], "train")
        return ShopGame(session, webshop_projection, (WEBSHOP_TEMPLATE_NO_HIS, WEBSHOP_TEMPLATE))
    if parallel:
        from web_agent_site.envs import WebAgentTextEnv
        game = [wrap(WebAgentTextEnv(server=env.server, seed=42, observation_mode="text",
                                     session_prefix=f"train{i}_")) for i in range(8)]
    else:
        game = wrap(env)
    return {str(i).zfill(5): i for i in range(500, 12087)}, game, manifest["sha256"]
