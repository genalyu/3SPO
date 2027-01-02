import unittest
from types import SimpleNamespace

from .core import Table
from .search import search, TaskTable


class Game:
    def reset(self, task):
        self.state = SimpleNamespace(admissible_commands=["go", "wait"])
        self.position = 0
        self.depth = 0
        return "0"

    def step(self, action):
        self.position += int(action == "go")
        self.depth += 1
        return str(self.position), int(self.position == 2), self.depth == 2, {}


class Policy:
    def __init__(self):
        self.version = 0
        self.versions = []

    def sample(self, q, n):
        self.versions.append(self.version)
        texts = ("<action>wait</action>", "<action>go</action>")
        return SimpleNamespace(version=self.version, texts=texts[:n])

    def learn(self, group, rewards):
        self.version += 1


    def learn_batch(self, groups):
        self.batch_size = len(groups)
        self.version += 1


class TestSearch(unittest.TestCase):
    def test_menu_floor_parent_snapshot(self):
        class Shop(Game):
            def reset(self, task):
                self.available = dict(has_search_bar=True, clickables=["Blue"])
                return super().reset(task)

            def question(self, *args):
                return "shop"

            def parse(self, text):
                return text, False

            def step(self, action):
                self.available["clickables"].clear()
                self.available["has_search_bar"] = False
                return action, 0, True, dict(task_score=0., terminal=True)

        class Draws(Policy):
            def sample(self, q, n):
                return SimpleNamespace(version=0, texts=("click[red]", "click[blue]", "search[x]"))

        class Scores(Table):
            def rewards(self, states, children):
                return [3., 2., 1.]

        for use_menu in (False, True):
            rows = []
            search(Shop(), "x", Scores(g=3), Draws(), rows.append, max_groups=1,
                   adaptive=False, floor_invalid=True, menu_floor=use_menu)
            group = rows[0]
            self.assertEqual(group["order"], [0, 1, 2])
            self.assertEqual(group["valid"], [False]*3)
            self.assertEqual(tuple(group["learning_rewards"]), (1., 2., 1.) if use_menu else (1.,)*3)
            if use_menu:
                self.assertEqual(group["menu_valid"], [False, True, True])
            else:
                self.assertNotIn("menu_valid", group)

    def test_shop_replay_probe(self):
        from collections import Counter
        class Shop(Game):
            calls = 0
            def question(self, *args):
                return "shop"
            def parse(self, text):
                return text.lower(), text.islower()
            def step(self, action):
                self.calls += 1
                obs, won, done, _ = super().step(action)
                return obs, won, done, dict(task_score=won, terminal=done)
        class Draws(Policy):
            def sample(self, q, n):
                return SimpleNamespace(version=self.version, texts=("go", "GO", "wait", "go")[:n])
        def run(probe):
            events, game = [], Shop()
            stats, _, _ = search(game, "x", Table(g=4), Draws(), events.append,
                                  max_groups=2, adaptive=False, replay_probe=probe)
            for row in events:
                row.pop("decision_seconds", None)
            return game.calls, events, stats
        probe = Counter()
        calls, events, stats = run(None)
        actual, new, logical = run(probe)
        self.assertEqual((events, stats), (new, logical))
        self.assertEqual(calls-actual, 6)
        self.assertEqual(probe, dict(saved_steps=2, saved_actions=4,
                                     executed_steps=2, executed_actions=4))
        self.assertEqual(events[0]["valid"], [True, False, True, True])

    def test_invalid_floor_keeps_search_order(self):
        class Invalid(Policy):
            def sample(self, q, n):
                return SimpleNamespace(version=self.version, texts=("bad", "<action>go</action>"))
        class Scores(Table):
            def rewards(self, path, children):
                return [1., .3]
        for mode in ("immediate", "batch", "delayed"):
            log = []
            stats, _, _ = search(Game(), 0, Scores(g=2), Invalid(), log.append,
                                 max_groups=1, mode=mode, floor_invalid=True)
            group = next(row for row in log if row["event"] == "group")
            self.assertEqual(group["order"], [0, 1])
            self.assertEqual(group["rewards"], (1., .3))
            self.assertEqual(group["learning_rewards"], (.3, .3))
            self.assertEqual(stats["skipped"], 1)
            self.assertEqual(stats["updates"], 0)

    def test_invalid_floor_preserves_valid_credit(self):
        class Mixed(Policy):
            def sample(self, q, n):
                return SimpleNamespace(version=self.version,
                                       texts=("bad", "<action>wait</action>", "<action>go</action>"))

            def learn(self, group, rewards):
                self.used = rewards
                super().learn(group, rewards)

        class Scores(Table):
            def rewards(self, path, children):
                return [.9, -.2, .6]

        for enabled in (False, True):
            policy = Mixed()
            search(Game(), 0, Scores(g=3), policy, lambda e: None,
                   max_groups=1, floor_invalid=enabled)
            self.assertEqual(policy.used, (-.2 if enabled else .9, -.2, .6))

    def test_cross_task_pruning(self):
        raw = Table(g=2)
        first, second = TaskTable(raw, "a"), TaskTable(raw, "b")
        for _ in range(10):
            first.record(("0", "0"), False)
        self.assertEqual(first.size(("0",)), 0)
        self.assertEqual(second.size(("0",)), 2)
        self.assertEqual(second.rewards(("0",), [("0", 0), ("1", 0)]),
                         Table(g=2).rewards(("0",), [("0", 0), ("1", 0)]))
        stats, _, _ = search(Game(), "x", raw, Policy(), lambda e: None,
                             max_groups=10, task_key="b")
        self.assertEqual(stats["groups"], 3)
        self.assertEqual(raw.count[("a", "0")], 10)
        self.assertEqual(raw.count[("b", "0")], 4)
        self.assertNotIn("0", raw.count)
        self.assertEqual(TaskTable(raw, "a").size(("0",)), 0)

    def test_schedule(self):
        for mode, versions in [("immediate", [0, 1, 2]), ("delayed", [0, 0, 0])]:
            p, events, table = Policy(), [], Table(g=2)
            s, stack, pending = search(Game(), "x", table, p, events.append,
                                       max_groups=3, mode=mode, adaptive=False)
            self.assertEqual(p.versions, versions)
            self.assertEqual(s["outcomes"], 4)
            self.assertEqual(s["wins"], 1)
            self.assertEqual(table.count["0"], 4)
            self.assertEqual(s["replays"], 4)
            self.assertEqual(events[2]["actions"], ("go", "go"))
            self.assertFalse(stack or pending)
            self.assertTrue(s["complete"])

    def test_cutoff_is_not_an_outcome(self):
        table = Table(g=2)
        s, stack, pending = search(Game(), "x", table, Policy(), lambda e: None,
                                   max_groups=1, mode="delayed")
        self.assertFalse(s["complete"])
        self.assertEqual(len(stack), 2)
        self.assertEqual(len(pending), 1)
        self.assertEqual(s["updates"], 0)
        self.assertEqual(table.count["0"], 0)

    def test_explicit_leaf_budget(self):
        p = Policy()
        stats, stack, pending = search(Game(), "x", Table(g=2), p, lambda e: None,
                                       max_groups=5, mode="delayed", max_outcomes=1)
        self.assertFalse(stats["complete"])
        self.assertTrue(stats["budget_end"])
        self.assertEqual(stats["discarded"], 2)
        self.assertEqual(stats["wins"], 1)
        self.assertFalse(stack or pending)
        self.assertEqual(p.versions, [0, 0])
        self.assertEqual(p.version, 2)

    def test_repeated_history_only_second_visit_wins(self):
        class Draws(Policy):
            def sample(self, q, n):
                sample = super().sample(q, n)
                sample.index = len(self.versions)-1
                if sample.index < 2:
                    sample.texts = (sample.texts[1-sample.index],)*2
                return sample

            def learn_batch(self, groups):
                self.indices = [s.index for s, _ in groups]
                super().learn_batch(groups)

        class Scores(Table):
            def rewards(self, states, children):
                return [1, 0]

        p = Draws()
        stats, _, _ = search(Game(), "x", Scores(g=2), p, lambda e: None,
            max_groups=3, mode="batch", adaptive=False, require_win=True, winning_path=True)
        self.assertEqual(stats["wins"], 1)
        self.assertEqual(p.indices, [0, 2])

    def test_protect_exact_winning_draw(self):
        class Duplicate(Policy):
            def sample(self, q, n):
                sample = super().sample(q, n)
                sample.texts = (sample.texts[1],)*2
                return sample

            def learn_batch(self, groups):
                self.items = list(groups)
                super().learn_batch(groups)

        class Scores(Table):
            def rewards(self, states, children):
                return [0., 1.]

        rows, p = [], Duplicate()
        search(Game(), "x", Scores(g=2), p, rows.append, max_groups=3, max_outcomes=1,
               mode="batch", adaptive=False, require_win=True, winning_path=True, protect_winners=True)
        self.assertEqual(rows[-1]["draws"], [1, 1])
        self.assertEqual([item[2] for item in p.items], [(False, True)]*2)
        self.assertEqual([item[1] for item in p.items], [(0., 1.)]*2)

    def test_winning_path(self):
        with self.assertRaises(ValueError):
            search(Game(), "x", Table(g=2), Policy(), print, max_groups=3, winning_path=True)
        for limit in (None, 1):
            p = Policy()
            stats, _, _ = search(Game(), "x", Table(g=2), p, lambda e: None,
                max_groups=3, mode="batch", adaptive=False, require_win=True,
                winning_path=True, max_outcomes=limit)
            self.assertEqual(stats["wins"], 1)
            self.assertEqual(p.batch_size, 2)
            self.assertEqual(stats["skipped"], stats["groups"]-2)

    def test_batch_win_gate(self):
        class Loss(Game):
            def step(self, action):
                obs, _, done, info = super().step(action)
                return obs, 0, done, info
        for game, expected in [(Loss(), 0), (Game(), 1)]:
            p = Policy()
            stats, stack, pending = search(game, "x", Table(g=2), p, lambda e: None,
                max_groups=3, mode="batch", adaptive=False, require_win=True)
            self.assertFalse(stack or pending)
            self.assertEqual(stats["outcomes"], 4)
            self.assertEqual(stats["updates"], expected)
            self.assertEqual(p.version, expected)
            self.assertEqual(stats["skipped"], 0 if expected else 3)
        with self.assertRaises(ValueError):
            search(Game(), "x", Table(g=2), Policy(), print, max_groups=3, require_win=True)

    def test_single_step_episode(self):
        p = Policy()
        stats, stack, pending = search(Game(), "x", Table(g=2), p, lambda e: None,
                                       max_groups=3, mode="batch", adaptive=False)
        self.assertEqual(p.versions, [0, 0, 0])
        self.assertEqual(p.batch_size, 3)
        self.assertEqual(stats["updates"], 1)
        self.assertFalse(stack or pending)

    def test_identical_siblings_keep_all_training_samples(self):
        class DuplicatePolicy(Policy):
            def sample(self, q, n):
                group = super().sample(q, n)
                group.texts = group.texts + (group.texts[1],)
                return group

            def learn(self, group, rewards):
                assert len(group.texts) == len(rewards) == 3
                super().learn(group, rewards)

        for unique, groups, leaves in [(False, 4, 9), (True, 3, 4)]:
            events = []
            stats, stack, pending = search(Game(), "x", Table(g=3), DuplicatePolicy(),
                events.append, max_groups=20, adaptive=False, unique_branches=unique)
            self.assertFalse(stack or pending)
            self.assertEqual((stats["groups"], stats["outcomes"]), (groups, leaves))
            self.assertEqual(stats["interactions"], groups*3)
            self.assertEqual(events[0]["order"], [1, 2, 0])
            if unique:
                self.assertEqual(events[0]["expanded"], [1, 0])
            else:
                self.assertNotIn("expanded", events[0])

    def test_repeat_cap_preserves_order_and_terminal_reward(self):
        class Deep(Game):
            def step(self, action):
                state, won, _, info = super().step(action)
                return state, won, self.depth == 3, info

        class Scores(Table):
            def rewards(self, path, children):
                return [.1, .9]

        events = []
        search(Deep(), "x", Scores(g=2), Policy(), events.append,
               max_groups=3, adaptive=False, cap_repeat=True)
        groups = [e for e in events if e["event"] == "group"]
        self.assertEqual([e["order"] for e in groups], [[1, 0]]*3)
        self.assertEqual([e["learning_rewards"] for e in groups],
                         [(.1, .9), (.1, .1), (.1, .9)])
        self.assertEqual([e["after"] for e in groups], [1, 1, 2])

    def test_duplicate_replay_budget_counts_only_matched_transitions(self):
        from .ledger import duplicate_replay_budget
        group = dict(event="group", prefix=["go","wait"], actions=["x","x","y","y"],
                     observations=["a","a","b","c"], terminal=[False]*4, won=[0]*4)
        x = duplicate_replay_budget([group, dict(event="boundary")])
        self.assertEqual(x, dict(draws=4, replay_steps=8, duplicate_draws=1,
                                 duplicate_replays=2, conflicts=1))
