import unittest

from .paired import compare, summarize


def report(seed, wins):
    return dict(split="valid_seen", react=True, seed=seed, n=140, wins=wins,
                outcomes={str(i): i < wins for i in range(140)})


class PairedTest(unittest.TestCase):
    def setUp(self):
        self.seeds = [1, 2, 3]
        self.a = [report(s, 14*s) for s in self.seeds]
        self.b = [report(s, 21*s) for s in reversed(self.seeds)]

    def test_exact(self):
        from .paired import exact_mcnemar
        self.assertEqual(exact_mcnemar(0, 0), 1.)
        self.assertEqual(exact_mcnemar(0, 6), .03125)
        self.assertAlmostEqual(exact_mcnemar(15, 6), .0783538818359375)
        self.assertEqual(exact_mcnemar(6, 15), exact_mcnemar(15, 6))
        with self.assertRaises(ValueError):
            exact_mcnemar(-1, 3)

    def test_one_seed(self):
        a, b = report(42, 2), report(42, 3)
        a["outcomes"]["0"], a["outcomes"]["9"] = False, True
        b["outcomes"] = dict(reversed(list(b["outcomes"].items())))
        r = compare([a], [b], [42])
        self.assertNotIn("paired", r)
        self.assertEqual(r["tasks"], dict(n=140, left_only=1, right_only=2,
                         both=1, neither=136, higher=1, lower=2, tied=137))
        self.assertAlmostEqual(r["differences"][0], -100/140)
        with self.assertRaises(ValueError):
            compare([a], [dict(b, seed=43)], [42])
        with self.assertRaises(ValueError):
            compare([a], [dict(b, native_thinking=False)], [42])

    def test_pair_by_seed(self):
        r = compare(self.a, self.b, self.seeds)
        self.assertEqual(r["differences"], [-5, -10, -15])
        self.assertEqual(r["paired"]["sd"], 5)
        self.assertAlmostEqual(r["paired"]["ci95"][1], 2.42069, places=4)
        self.assertAlmostEqual(summarize([1,2,3,4,5])["ci95"][1], 4.96324, places=4)

    def test_environment_integer_flags(self):
        for r in self.a:
            r["outcomes"] = {k: int(v) for k, v in r["outcomes"].items()}
        self.assertEqual(compare(self.a, self.b, self.seeds)["left"], [10, 20, 30])
        for invalid in (2, 1.0, "1"):
            self.a[0]["outcomes"]["0"] = invalid
            with self.assertRaises(ValueError):
                compare(self.a, self.b, self.seeds)

    def test_reject_bad_inputs(self):
        for bad in (self.b[:-1], self.b + self.b[:1]):
            with self.assertRaises(ValueError):
                compare(self.a, bad, self.seeds)
        for change in (dict(react=False), dict(native_thinking=False), dict(wins=0), dict(seed=7),
                       dict(outcomes={"x"+k:v for k,v in self.b[0]["outcomes"].items()})):
            with self.assertRaises(ValueError):
                compare(self.a, [dict(self.b[0], **change)] + self.b[1:], self.seeds)

    def test_shopping(self):
        from .paired import shopping
        def make(seed, score):
            shared = dict(n=1, score=score, wins=0, success=0.)
            other = dict(n=499, score=1., wins=499, success=1.)
            return dict(seed=seed, inventory="digest", world=2, task_scores=[score]+[1.]*499,
                        n=500, wins=499, success=499/500, score=(499+score)/500,
                        shared=dict(tasks=[0], metrics=shared),
                        unshared=dict(tasks=list(range(1,500)), metrics=other))
        left = [make(s, .5) for s in self.seeds]
        right = [make(s, .25) for s in reversed(self.seeds)]
        one = shopping([left[0]], [right[-1]], [1])
        self.assertEqual(one["tasks"]["full"]["higher"], 1)
        cells = one["tasks"]["full"]["transitions"]
        self.assertEqual(cells["partial_to_partial"], dict(n=1, delta=.25))
        self.assertEqual(cells["full_to_full"]["n"], 499)
        from .paired import score_transitions
        cross = score_transitions([(.5, 0.), (.75, 1.), (.25, 0.)])
        self.assertEqual(cross["zero_to_partial"], dict(n=2, delta=.75))
        self.assertEqual(cross["full_to_partial"], dict(n=1, delta=-.25))
        self.assertEqual(one["tasks"]["full"]["both"], 499)
        self.assertNotIn("paired", one["metrics"]["full_score"])
        self.assertAlmostEqual(one["metrics"]["full_score"]["differences"][0], .05)
        result = shopping(left, right, self.seeds)["metrics"]
        self.assertAlmostEqual(result["full_score"]["paired"]["mean"], .05)
        self.assertEqual(result["full_success"]["differences"], [0.]*3)
        self.assertEqual(result["shared_score"]["paired"]["mean"], 25.)
        for change in (dict(world=1), dict(inventory="other"), dict(task_scores=[1.]*500)):
            with self.assertRaises(ValueError):
                shopping(left, [dict(right[0], **change)]+right[1:], self.seeds)

    def test_fixed_seed_table(self):
        from .paired import fixed_seed_table
        arms = {}
        for name in ("search","grpo","hgpo"):
            p = dict(seed=42,model_config="same",react=True,no_native_thinking=True,
                     learning_rate=1e-6,fp32_master=True,mode="batch" if name=="search" else name)
            m = dict(protocol=p,index=16,version=12,tokens=400)
            b = dict(episodes=16,solved=5,interactions=100,prompt=300,generation=100,updates=12)
            if name=="search":
                b=dict(episodes=16,solved=5,totals=dict(b,replays=350))
            pairs = {}
            for split,n in (("valid_seen",140),("valid_unseen",134)):
                pairs[split]=dict(report(42,10),split=split,n=n,steps=250,invalid=25,
                    answers_checked=250,native_thinking=False,
                    outcomes={str(i):i<10 for i in range(n)},
                    shards=[dict(rank=0,world=1,sampling_seed=42,n=n)])
            arms[name]=m,b,pairs
        x=fixed_seed_table(arms)
        self.assertEqual(x["training"]["search"]["simulator_steps"],450)
        self.assertEqual(x["training"]["hgpo"]["simulator_steps"],100)
        self.assertEqual(x["pairs"]["valid_unseen"]["grpo"]["tasks"]["both"],10)
        for obj,k,v in [(m,"tokens",401),(p,"learning_rate",.1),(pairs["valid_seen"],"answers_checked",0)]:
            old=obj[k]
            obj[k]=v
            with self.assertRaises(ValueError):
                fixed_seed_table(arms)
            obj[k]=old
        base, budget, reports = arms["search"]
        from .paired import search_pair
        tasks = list(range(16))
        budget["totals"]["groups"] = 18
        control = base, budget, tasks, reports
        changed = dict(base, protocol=dict(base["protocol"], learning_rate=1e-7))
        other = dict(budget, totals=dict(budget["totals"], groups=39))
        treatment = changed, other, tasks, reports
        pair = search_pair(control, treatment, "learning_rate")
        self.assertEqual(pair["training"]["variant"]["groups"], 39)
        self.assertEqual(pair["training"]["control"]["groups"], 18)
        prior = control
        for change in ("require_win", "winning_path", "protect_winners"):
            new = dict(base, protocol=dict(prior[0]["protocol"], **{change: True}))
            arm = new, budget, tasks, reports
            out = search_pair(prior, arm, change)
            self.assertEqual(out["pairs"]["valid_seen"]["mcnemar_p_unadjusted"], 1.)
            if change != "require_win":
                bad = dict(base, protocol=dict(base["protocol"], **{change: True}))
                with self.assertRaises(ValueError):
                    search_pair(control, (bad, budget, tasks, reports), change)
            prior = arm
        for invalid in (control, (changed, other, tasks[::-1], reports),
                        (dict(changed, tokens=401), other, tasks, reports),
                        (dict(changed, protocol=dict(changed["protocol"], floor_invalid=True)),
                         other, tasks, reports)):
            with self.assertRaises(ValueError):
                search_pair(control, invalid, "learning_rate")

    def test_completion_alignment(self):
        from .paired import outcome_alignment
        g = dict(event="group", prefix=[], actions=["a","b","c","c","d"], rewards=[0,1,3,3,2])
        def end(a, won):
            return dict(event="outcome", actions=[a, "finish"], won=won)
        boundary = dict(event="boundary")
        rows = [g, end("a", 1), end("b", 0), end("d", 1), end("d", 0),
                g, boundary, g, boundary]
        x = outcome_alignment(rows)
        self.assertEqual((x["unknown"], x["failed_only"], x["won_only"], x["mixed"]), (9,1,1,1))
        self.assertEqual(x["reversed"], 1)
        self.assertEqual(x["success_below_max"], 1)
        rows[0] = dict(g, learning_rewards=[1,1,0,0,0])
        self.assertEqual(outcome_alignment(rows)["tied"], 1)
        with self.assertRaises(ValueError):
            outcome_alignment(rows[:-1])
