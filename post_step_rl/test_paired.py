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
        result = shopping(left, right, self.seeds)["metrics"]
        self.assertAlmostEqual(result["full_score"]["paired"]["mean"], .05)
        self.assertEqual(result["full_success"]["differences"], [0.]*3)
        self.assertEqual(result["shared_score"]["paired"]["mean"], 25.)
        for change in (dict(world=1), dict(inventory="other"), dict(task_scores=[1.]*500)):
            with self.assertRaises(ValueError):
                shopping(left, [dict(right[0], **change)]+right[1:], self.seeds)
