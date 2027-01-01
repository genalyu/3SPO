import unittest
from .cost import summarize
from .ledger import audit, coverage


class LedgerTest(unittest.TestCase):
    def test_closed_roots_after_resume(self):
        parent = dict(index=2, tokens=9, version=1, protocol=dict(mode="immediate"))
        stats = dict(groups=0, interactions=0, replays=0, outcomes=0, wins=0,
                     skipped=0, updates=0, discarded=0, pruned=1, complete=True, budget_end=False)
        gates = dict(decisions=1, observed_closed=1, only_other_history=1,
                     would_open_local=1, would_close_local=0)
        rows = [dict(task=str(i), episode=i, tokens=9, event="boundary", stats=stats,
                     version=1, pending=0, frontier=0, episode_gates=gates) for i in (2, 3)]
        r = coverage(rows, dict(parent, index=4), parent)
        self.assertEqual((r["updated"], r["sampled"], r["root_closed"],
                          r["longest_without_update"], r["tracked"]), (0, 0, 2, 2, 2))
        gates["only_other_history"] = 2
        with self.assertRaises(ValueError):
            coverage(rows, dict(parent, index=4), parent)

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
            from .ledger import repeat_credit
            repeated = [dict(group, prefix=["b"]), rows[1],
                        dict(rows[2], stats=dict(stats, replays=2))]
            credit = repeat_credit(repeated, final)["by_kind"]
            self.assertEqual(credit["repeated"]["positive"], 1)
            self.assertAlmostEqual(credit["repeated"]["advantage"], 1.)
            self.assertEqual(credit["different"]["negative"], 1)
            repeated[0]["actions"] = ["invalid action", "b"]
            self.assertEqual(repeat_credit(repeated, final)["by_kind"]["invalid"]["negative"], 1)
            self.assertEqual(repeat_credit(rows, final)["by_kind"]["initial"]["samples"], 2)
            r = coverage(rows + [group], final)
            self.assertEqual((r["solved"], r["updated"], r["tracked"]), (1, 1, 0))
            with self.assertRaises(ValueError):
                coverage(rows[:-1], final)
            for count, key in [(1,"0-1"), (2,"2-5"), (5,"2-5"), (6,"6-10"),
                               (10,"6-10"), (11,"11-20"), (20,"11-20"), (21,"21+")]:
                timed = dict(group, cardinality=count, decision_seconds=.25, actions=["a","a"])
                report = summarize([timed]+rows[1:], final)
                self.assertEqual(report["totals"]["policy_tokens"], 9)
                self.assertEqual(report["buckets"][key]["duplicate"], 1)
                timed["actions"] = ["invalid action"] * 2
                b = summarize([timed]+rows[1:], final)["buckets"][key]
                self.assertEqual((b["invalid"], b["duplicate"]), (2, 0))
                with self.assertRaises(ValueError):
                    summarize([dict(timed, decision_seconds=float("nan"))]+rows[1:], final)
            shop = dict(final, protocol=dict(final["protocol"], webshop=True))
            sampled = dict(group, valid=[True,True], scores=[.4,1.], ended=[True,True],
                           actions=["search[x]", "search[y]"], cardinality=1, decision_seconds=.2)
            timed_rows = [sampled, rows[1], dict(rows[2], episode_seconds=2.)]
            report = summarize(timed_rows, shop)
            self.assertEqual(report["buckets"]["controls-0-1"]["distinct"], 2)
            self.assertEqual(report["totals"]["updates_per_hour"], 1800.)
            self.assertNotIn("training_seconds", summarize([sampled]+rows[1:], shop)["totals"])
            with self.assertRaises(ValueError):
                summarize(timed_rows, final)
            for bad in (rows[:-1], rows[1:], [dict(group, tokens=8)] + rows[1:],
                        [dict(group, after=1-group["after"])] + rows[1:]):
                with self.assertRaises(ValueError):
                    audit(bad, final)
            with self.assertRaises(ValueError):
                audit(rows, dict(final, version=2))
