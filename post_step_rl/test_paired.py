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
