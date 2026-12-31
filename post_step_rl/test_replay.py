import json
import unittest
from .core import Table
from .test_search import Game, Policy
from .search import search
from .replay import replay_episode


class TestReplay(unittest.TestCase):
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
