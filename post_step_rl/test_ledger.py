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

    def test_repeated_prefix(self):
        final = dict(index=1, tokens=12, version=1,
                     protocol=dict(mode="batch", require_win=True, winning_path=True))
        common = dict(task="x", episode=0)
        def group(i):
            return dict(common, event="group", group=i, behavior=0, after=0, tokens=4*(i+1),
                        lengths=[1,1], prompt_length=1, prefix=["a"] if i else [], rewards=[0,1],
                        actions=["a","b"] if i else ["a","a"], observations=["a","b"],
                        terminal=[bool(i)]*2, won=[0,int(i==2)], response_ids=[2,3],
                        behavior_lp=[-1]*2, reference_lp=[-1]*2)
        stats = dict(groups=3, interactions=6, replays=4, outcomes=4, wins=1, skipped=1,
                     updates=1, discarded=0, pruned=0, complete=True, budget_end=False)
        rows = [group(0)]
        for i in (1, 2):
            rows.append(group(i))
            for a in ("b", "a"):
                rows.append(dict(common, event="outcome", actions=["a",a], tokens=4*(i+1),
                                 won=int(i==2 and a=="b")))
        rows.append(dict(common, event="boundary", stats=stats, tokens=12, version=1, pending=0, frontier=0))
        self.assertEqual(audit(rows, final)["skipped"], 1)
        final["protocol"]["protect_winners"] = True
        for row in rows:
            if row["event"] == "outcome":
                row["draws"] = [1 if row["tokens"] == 8 else 0, int(row["actions"][1] == "b")]
        self.assertEqual(audit(rows, final)["skipped"], 1)
        expected = dict(winning_draws=2, affected_draws=1, affected_groups=1, affected_updates=1)
        self.assertEqual(coverage(rows, final)["protection"], expected)
        rows[6]["won"] = 1
        stats["wins"] = 2
        self.assertEqual(coverage(rows, final)["protection"],
                         dict(expected, winning_draws=3, affected_draws=2, affected_groups=2))
        rows[6]["won"] = 0
        stats["wins"] = 1
        rows[2]["draws"][1] = 0
        with self.assertRaisesRegex(ValueError, "winning draw"):
            audit(rows, final)
        rows[2]["draws"][1] = 1
        stats["skipped"] = 0
        with self.assertRaisesRegex(ValueError, "skipped"):
            audit(rows, final)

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
            filtered = dict(final, protocol=dict(final["protocol"], unique_branches=True))
            branch = dict(group, order=[1,0], expanded=[1,0])
            self.assertEqual(audit([branch]+rows[1:], filtered)["interactions"], 2)
            with self.assertRaisesRegex(ValueError, "expanded branches"):
                audit([dict(branch, expanded=[1])]+rows[1:], filtered)
            with self.assertRaisesRegex(ValueError, "unexpected branch filter"):
                audit([branch]+rows[1:], final)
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

    def test_closed_credit(self):
        from .ledger import closed_credit
        p = dict(mode="immediate", leaf_cap=1, alpha=1., failures=1, threshold=.1,
                 group_size=2, decay=.1, fixed=None, terminal=.5, scale=.5, omit=None)
        final = dict(index=2, tokens=12, version=1, protocol=p)
        rows = []
        for i in range(2):
            common = dict(task=str(i), episode=i, tokens=6*(i+1))
            rows.append(dict(common, event="group", group=0, behavior=0, after=i,
                prompt="your current observation is:\nroot%d\nYour admissible actions of the current"%i,
                prefix=[], lengths=[1,1], prompt_length=2, rewards=[.5,.5] if not i else [.5,0.],
                actions=["a","b"], observations=["x","root1" if i else "y"],
                terminal=[not i,True], won=[0,0], response_ids=[2,3],
                behavior_lp=[-1]*2, reference_lp=[-1]*2))
            rows.append(dict(common, event="outcome", actions=["b" if i else "a"], won=0))
            stats = dict(groups=1, interactions=2, replays=0, outcomes=1, wins=0,
                         updates=i, discarded=1-i, pruned=i, skipped=1-i, complete=bool(i), budget_end=not i)
            rows.append(dict(common,event="boundary",stats=stats,version=i,pending=0,frontier=0))
        self.assertEqual(closed_credit(rows,final)["closed_positive"],1)
        p["fixed"] = [.25,.25]
        rows[0]["rewards"] = [.25,.25]
        rows[3].update(terminal=[False,False], observations=["x","y"], rewards=[.5,.25])
        rows.insert(4,dict(rows[3], prefix=["b"], group=1, behavior=1, tokens=18,
                           actions=["c","d"], observations=["z","w"],
                           terminal=[True,True], rewards=[.25,.25]))
        rows[5].update(tokens=18,actions=["b","c"])
        rows[6].update(tokens=18)
        rows[6]["stats"].update(groups=2, interactions=4, replays=2, skipped=1,
                                discarded=1, complete=False, budget_end=True)
        final["tokens"] = 18
        report = closed_credit(rows,final)
        self.assertEqual((report["mixed"],report["preferred"],report["preferred_without_shape"]),(1,1,0))
        self.assertEqual(report["preferred_guarded"],0)
        rows[3]["rewards"][0] = .4
        with self.assertRaisesRegex(ValueError,"reward reconstruction"):
            closed_credit(rows,final)

    def test_partial_branch_counts(self):
        from .ledger import branch_counts
        g = dict(event="group", episode=1, group=0, prefix=["go"], actions=["go"]*2,
                 observations=["x"]*2, terminal=[False]*2, won=[0]*2, rewards=[0]*2)
        h = dict(g, group=1, observations=["x","y"], rewards=[0,1])
        end = dict(event="boundary", episode=1, stats=dict(groups=2))
        a,b = branch_counts([g,h,end,dict(g,episode=2)])
        self.assertEqual((a["repeated_prefixes"],a["identical_siblings"],a["all_identical"],
                          a["tied_groups"],a["draws"]), (1,1,1,1,4))
        self.assertTrue(a["finished"])
        self.assertFalse(b["finished"])
        self.assertEqual(b["repeated_prefixes"],0)
        with self.assertRaises(ValueError):
            branch_counts([h])

    def test_closed_guard_preserves_gate_and_other_scores(self):
        from .variants import Variant
        a, b = Variant(fixed=[.2,.3]), Variant(fixed=[.2,.3], guard_closed=True)
        for table in (a,b):
            for _ in range(10):
                table.record(["dead"], False)
            table.record(["solved"], True)
            self.assertEqual(table.size(["dead"]),0)
        children=[("dead",0),("dead",1),("new",0),("solved",0),("root",0)]
        original, guarded = [v.rewards(["root"],children) for v in (a,b)]
        self.assertEqual(original[1:],guarded[1:])
        self.assertEqual(original[0],.5)
        self.assertEqual(guarded[0],.2)

    def test_first_difference(self):
        from .ledger import first_difference
        a = dict(event="group", task="t", episode=0, group=0, behavior=0, prefix=[],
                 prompt="q", prompt_length=1, cardinality=2, response_ids=[1], lengths=[1],
                 actions=["x"], observations=["y"], terminal=[True], won=[0],
                 rewards=[0], order=[0], after=0, behavior_lp=[-2.], reference_lp=[-1.])
        b = dict(a, behavior_lp=[-2.25], decision_seconds=5)
        loss = dict(event="outcome", episode=0, task="t", actions=["x"], won=0)
        r = first_difference([a,loss,a], [b,loss,dict(a,response_ids=[3],rewards=[1])])
        self.assertEqual((r["groups"],r["failures"],r["difference"]), (1,1,"response_ids"))
        self.assertEqual(r["first_numeric"]["max_abs"],.25)
        self.assertEqual(first_difference([a],[dict(a,rewards=[1])])["difference"],"rewards")
        self.assertEqual(first_difference([a],[])["difference"],"right_ended")
        self.assertIsNone(first_difference([a],[b])["difference"])

    def test_protection_prefix(self):
        from .ledger import protection_prefix
        a = dict(event="group", task="t", episode=0, group=0, behavior=0, prefix=[],
                 prompt="q", prompt_length=1, cardinality=2, response_ids=[1,2], lengths=[1,1],
                 actions=["x","y"], observations=["a","b"], terminal=[True,True], won=[1,0],
                 rewards=[1,0], learning_rewards=[0,1], order=[0,1], after=0,
                 behavior_lp=[-2.,-2.], reference_lp=[-1.,-1.])
        win = dict(event="outcome", episode=0, task="t", actions=["x"], won=1)
        end = dict(event="boundary", episode=0, task="t", stats=dict(groups=1,skipped=0),
                   version=1,pending=0,frontier=0)
        control = [a,win,end]
        variant = [a,dict(win,draws=[0]),end]
        for suffix in ([], [dict(a,episode=1)]):
            result = protection_prefix(control+suffix, variant)
            self.assertTrue(result["matched"])
            self.assertEqual(result["first_affected_episode"], 0)
        for field, value in (("behavior_lp",[-3.,-2.]),("learning_rewards",[1,0]),
                             ("response_ids",[1,3])):
            self.assertFalse(protection_prefix([dict(a,**{field:value}),win,end],variant)["matched"])
        no_change = dict(a,learning_rewards=[1,0])
        result = protection_prefix([no_change,win,end],[no_change,*variant[1:]])
        self.assertTrue(result["matched"])
        self.assertIsNone(result["first_affected_episode"])
