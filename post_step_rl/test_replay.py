import json
import unittest
from .core import Table
from .test_search import Game, Policy
from .search import search
from .replay import replay_episode


class TestReplay(unittest.TestCase):
    def test_repeated_success(self):
        p = Policy()
        sample = p.sample
        def repeat(q, n):
            result = sample(q, n)
            result.texts = ("<action>go</action>",) * n
            return result
        p.sample = repeat
        events = []
        stats, _, _ = search(Game(), "x", Table(g=2), p, events.append,
                             max_groups=3, mode="batch", adaptive=False)
        events.append(dict(event="boundary", stats=stats, version=p.version))
        rows = json.loads(json.dumps(events))
        for row in rows:
            if row["event"] == "group":
                row.update(lengths=[1, 1], response_ids=[1, 1])
        protocol = dict(mode="batch", max_groups=3, leaf_cap=None,
                        no_backtrack=False, uniform=True, react=False)
        result, _ = replay_episode(Game(), "x", Table(g=2), rows,
                                   lambda ids: "<action>go</action>", protocol)
        self.assertEqual((result["wins"], result["unique_paths"],
                          result["unique_wins"], result["repeated_wins"]), (4, 1, 1, 3))

    def test_replay(self):
        for mode in ("immediate", "delayed", "batch"):
            events = []
            p = Policy()
            stats, _, _ = search(Game(), "x", Table(g=2), p, events.append,
                                 max_groups=3, mode=mode, adaptive=False)
            events.append(dict(event="boundary", stats=stats, version=p.version))
            rows = json.loads(json.dumps(events))
            for row in rows:
                if row["event"] == "group":
                    row.update(lengths=[1,1], response_ids=[0,1])
            protocol = dict(mode=mode, max_groups=3, leaf_cap=None,
                            no_backtrack=False, uniform=True, react=False)
            def replay():
                return replay_episode(Game(), "x", Table(g=2), rows,
                    lambda ids: "<action>" + ("wait","go")[ids[0]] + "</action>", protocol)
            result, version = replay()
            self.assertEqual(version, p.version)
            self.assertEqual(result["winning_candidates"], 1)
            for field, value in [("rewards", [1.,1.]), ("response_ids", [1,1]),
                                 ("order", [0,1]), ("terminal", [True,False])]:
                old = rows[0][field]
                rows[0][field] = value
                with self.assertRaises(ValueError):
                    replay()
                rows[0][field] = old

    def test_cross_task_pruning(self):
        from .replay import GateAudit
        table = GateAudit(Table(x=2))
        table.begin("first")
        table.record(["shared","shared"], False)
        self.assertGreater(table.size(["shared"]), 0)
        table.record(["shared"], False)
        self.assertEqual(table.size(["shared"]), 0)
        self.assertEqual(table.summary["would_open_local"], 0)
        table.begin("second")
        self.assertEqual(table.size(["shared"]), 0)
        self.assertEqual(table.summary["only_other_history"], 1)
        self.assertEqual(table.summary["would_open_local"], 1)
        table.record(["shared"], True)
        table.begin("first")
        self.assertGreater(table.size(["shared"]), 0)
        self.assertEqual(table.summary["would_close_local"], 1)
