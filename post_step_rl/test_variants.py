import argparse
import unittest

from .core import Table
from .variants import Variant, options, from_args


class Controls(unittest.TestCase):
    def test_default(self):
        p = argparse.ArgumentParser()
        options(p)
        a, b = Table(), from_args(p.parse_args([]))
        path = ["x", "y"]
        candidates = [("x", 0), ("y", 1), ("z", 0)]
        for step in range(30):
            self.assertEqual(a.rewards(path, candidates), b.rewards(path, candidates))
            self.assertEqual(a.size(path), b.size(path))
            for obj in (a, b):
                obj.record(path, step == 0)

    def test_components(self):
        def score(**kwargs):
            obj = Variant(fixed=[.3,.2], **kwargs)
            obj.record(["z"], True)
            return obj.rewards(["x"], [("z", 1)])[0]
        self.assertAlmostEqual(score(), .9)
        self.assertAlmostEqual(score(omit="shape"), .8)
        self.assertAlmostEqual(score(omit="novelty"), .6)
        self.assertAlmostEqual(score(terminal=.25), .65)
        self.assertAlmostEqual(score(scale=1), 1.8)
        with self.assertRaises(ValueError):
            Variant(fixed=[.3,.3])

    def test_gate(self):
        for x, z in [(5,.05),(10,.1),(20,.2),(50,.3)]:
            obj = Variant(failures=x, threshold=z)
            for _ in range(x):
                self.assertEqual(obj.size(["x"]), 8)
                obj.record(["x"], False)
            self.assertEqual(obj.size(["x"]), 0)
