import unittest
import torch
from .grpo import advantages, token_loss


class TestTrajectory(unittest.TestCase):
    def test_menu_before_transition(self):
        from .grpo import collect, offered
        from types import SimpleNamespace as NS
        class Game:
            state = NS(admissible_commands=[])
            def reset(self, task):
                self.available = dict(has_search_bar=False, clickables=["Blue"])
                return "first"
            def question(self, *args):
                return "pick"
            def parse(self, text):
                return text, False
            def step(self, action):
                self.available = dict(has_search_bar=True, clickables=[])
                return "end", False, True, {}
        policy = NS(react=False, sample_many=lambda qs: [NS(texts=[x]) for x in
                    ("click[blue]", "search[blue]")])
        paths = collect([Game(), Game()], None, policy, menu=True)
        self.assertEqual([p[0][-1] for p in paths], [True, False])
        self.assertFalse(offered("search[ ]", dict(has_search_bar=True)))

    def test_constant_penalties(self):
        from .hgpo import history_advantages
        for n in (120, 131, 239, 261):
            flags = [[True]*(n-1), [True]]
            scores, adv = advantages([0., 0.], flags)
            self.assertEqual(adv.count_nonzero(), 0)
            legacy = advantages([0., 0.], flags, exact_ties=False)[1]
            torch.testing.assert_close(legacy, (scores-scores.mean())/(scores.std()+1e-6))
            for mode in ("mean_norm", "mean_std_norm"):
                _, adv = history_advantages([["x"]*len(f) for f in flags], [0., 0.], flags, mode=mode)
                self.assertEqual(adv.count_nonzero(), 0)

    def test_tied_cold_start(self):
        # With a matching reference and empty Adam moments, two tied
        # updates must preserve both BF16 parameters and FP32 masters.
        from .master import MasterAdamW
        from .update import finish
        from .hgpo import history_advantages
        flags = [[True] * 119, [True]]
        paths = [["x"] * len(row) for row in flags]
        for adv in (advantages([0., 0.], flags)[1],
                    history_advantages(paths, [0., 0.], flags, mode="mean_norm")[1]):
            p = torch.nn.Parameter(torch.zeros_like(adv, dtype=torch.bfloat16))
            opt = MasterAdamW([p], 1e-6)
            for _ in range(2):
                lp = p.float() - 1
                mask = torch.ones_like(lp, dtype=torch.bool)
                loss = token_loss(lp, lp.detach(), torch.full_like(lp, -1), mask, adv)
                (loss / adv.numel()).backward()
                finish(opt)
                opt.zero_grad()
                self.assertEqual(p.count_nonzero().item(), 0)
                self.assertEqual(opt.masters[0].count_nonzero().item(), 0)

    def test_unequal_lengths(self):
        s, a = advantages([1, 0], [[False], [True, False]])
        values = torch.tensor([1., -.1, 0.])
        torch.testing.assert_close(s, values)
        torch.testing.assert_close(a, (values-values.mean())/(values.std()+1e-6))
        with self.assertRaises(ValueError):
            advantages([1, 0], [[], [False]])

    def test_mask_and_clipping(self):
        lp = torch.tensor([[0., 0., -100.]], requires_grad=True)
        old = torch.tensor([[-1., 0., 0.]])
        mask = torch.tensor([[True, True, False]])
        loss = token_loss(lp, old, lp.detach(), mask, 1.)
        loss.backward()
        torch.testing.assert_close(loss, torch.tensor(-2.2))
        torch.testing.assert_close(lp.grad, torch.tensor([[0., -1., 0.]]))

    def test_hgpo(self):
        self.test_group("hgpo")

    def test_executable(self):
        from .grpo import project
        text = "<think>x</think><action>go</action><action>wait</action>"
        self.assertEqual(project(None, text, ["go", "wait"]), ("invalid action", True))
        for method in ("grpo", "hgpo"):
            self.test_group(method, True)

    def test_group(self, method="grpo", executable=False):
        from .test_search import Game
        from .test_policy import Tiny
        from .policy import Group, Policy, logprobs
        from .grpo import train_group
        actor = Tiny()
        p = Policy(None, actor, Tiny(), torch.optim.SGD(actor.parameters(), lr=.1))
        def sample(q, n):
            win = len(events) < 2
            ids = torch.tensor([[0, int(win)]])
            lp = logprobs(actor, ids, 1).detach()
            text = "<action>go</action>" if win else "<action>wait</action>"
            if executable and not win:
                text = "<think>x</think><action>go</action><action>wait</action>"
            return Group(p.version, (text,), ids, torch.ones_like(lp, dtype=torch.bool), lp, lp)
        p.sample = sample
        events = []
        self.assertEqual(train_group(Game(), "task", p, events.append, n=2, method=method,
                                     penalize_unexecutable=executable), 1)
        self.assertEqual([x["behavior"] for x in events[:-1]], [0]*4)
        self.assertEqual(events[-1]["generation"], 4)
        self.assertEqual(p.version, 1)
        self.assertAlmostEqual(events[-1]["scores"][1], 10. if executable else 9.9, places=5)
        self.assertAlmostEqual(events[-1]["scores"][-1], -.1, places=5)
        self.assertGreater(actor.logits[1].item(), actor.logits[0].item())
        from .trajectory_audit import audit
        tokens = 0
        for row in events:
            if row["event"] == "step":
                tokens += row["prompt_length"] + len(row["response_ids"])
            row.update(episode=0, task="x", tokens=tokens)
        manifest = dict(protocol=dict(win_reward=10., invalid_penalty=.1, validity="executable" if executable else "format", mode=method), index=1, version=1, tokens=tokens)
        self.assertEqual(audit(events, manifest, n=2)["wins"], 1)
        from .trajectory_audit import audit_runs
        from pathlib import Path
        from tempfile import TemporaryDirectory
        import json
        with TemporaryDirectory() as tmp:
            markers = []
            for i, task in enumerate(["x", "y"]):
                run = Path(tmp)/str(i)
                marker = run/f"step-{i+1}"/"complete.json"
                marker.parent.mkdir(parents=True)
                if i:
                    (run/"previous.json").write_text(markers[0].read_text())
                marker.write_text(json.dumps(dict(manifest,index=i+1,version=i+1,tokens=tokens*(i+1))))
                (run/"protocol.json").write_text(json.dumps(manifest["protocol"]))
                with (run/"events.jsonl").open("w") as out:
                    for row in events:
                        r = dict(row,episode=i,task=task,tokens=row["tokens"]+i*tokens)
                        r["behavior" if r["event"]=="step" else "version"] += i
                        print(json.dumps(r),file=out)
                    print("unused tail",file=out)
                markers.append(marker)
            self.assertEqual(audit_runs(markers, ["x","y"], 2)["solved"],2)
            with self.assertRaisesRegex(ValueError, "task sequence"):
                audit_runs(markers, ["y","x"], 2)
            (run/"previous.json").write_text("{}")
            with self.assertRaisesRegex(ValueError, "parent manifest"):
                audit_runs(markers, ["x","y"], 2)
        for key, val in (("scores", [0.]*4), ("advantages", [0.]*4), ("version", 2)):
            with self.assertRaises(ValueError):
                audit(events[:-1]+[{**events[-1],key:val}], manifest, n=2)
        with self.assertRaises(ValueError):
            audit(events[:-1], manifest, n=2)

    def test_shopping_partial_and_validity(self):
        from .test_policy import Tiny
        from .policy import Group, Policy, logprobs
        from .grpo import train_group
        from .shop_game import ShopGame
        from .test_shop_eval import Session
        from .trajectory_audit import audit
        for method, menu in (("grpo", False), ("hgpo", False), ("grpo", True), ("hgpo", True)):
            actor = Tiny()
            p = Policy(None, actor, Tiny(), torch.optim.SGD(actor.parameters(), lr=.1))
            events = []
            def sample(q, n):
                ids = torch.tensor([[0, 1]])
                lp = logprobs(actor, ids, 1).detach()
                return Group(0, ("answer",), ids, torch.ones_like(lp, dtype=torch.bool), lp, lp)
            p.sample = sample
            env = ShopGame(Session(), lambda texts: (["click[buy now]"], [0]),
                           ("{task_description}", "{action_history}"))
            self.assertEqual(train_group(env, 1, p, events.append, n=2, method=method, penalize_unexecutable=menu), 0)
            for row in events:
                row.update(episode=0, task="00001")
                row.setdefault("tokens", 8)
            manifest = dict(protocol=dict(mode=method, webshop=True, hgpo_mode="mean_norm", win_reward=10.,
                            invalid_penalty=.1, validity="menu" if menu else "format"), tokens=8, index=1, version=1)
            report = audit(events, manifest, n=2)
            self.assertEqual(report["invalid"], 0 if menu else 4)
            if method == "hgpo":
                wrong = dict(manifest, protocol=dict(manifest["protocol"], hgpo_mode="mean_std_norm"))
                with self.assertRaisesRegex(ValueError, "HGPO normalization"):
                    audit(events, wrong, n=2)
            self.assertEqual(events[1]["task_score"], .6)
            self.assertEqual(report["wins"], 0)
            events[1]["task_score"] = 1.
            with self.assertRaises(ValueError):
                audit(events, manifest, n=2)
