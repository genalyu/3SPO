import unittest
from .ledger import audit


class LedgerTest(unittest.TestCase):
    def test_schedules(self):
        for mode in ("immediate", "delayed"):
            final = dict(index=1, tokens=9, version=1, protocol=dict(mode=mode, leaf_cap=1))
            common = dict(task="x", episode=0, tokens=9)
            group = dict(common, event="group", group=0, behavior=0, after=int(mode=="immediate"),
                         lengths=[1,2], prompt_length=3, prefix=[], rewards=[0,1],
                         actions=["a","b"], observations=["a","b"], terminal=[True,True],
                         won=[0,1], response_ids=[2,3,4], behavior_lp=[-1]*3, reference_lp=[-1]*3)
            stats = dict(groups=1, interactions=2, replays=0, outcomes=1, wins=1, skipped=0,
                         updates=1, discarded=1, pruned=0, complete=False, budget_end=True)
            rows = [group, dict(common, event="outcome", won=1),
                    dict(common, event="boundary", stats=stats, version=1, pending=0, frontier=0)]
            self.assertEqual(audit(rows, final)["generation"], 3)
            for bad in (rows[:-1], rows[1:], [dict(group, tokens=8)] + rows[1:],
                        [dict(group, after=1-group["after"])] + rows[1:]):
                with self.assertRaises(ValueError):
                    audit(bad, final)
            with self.assertRaises(ValueError):
                audit(rows, dict(final, version=2))
