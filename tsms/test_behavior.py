import unittest

import numpy as np

from tsms.behavior import fit_cell, score, summarize


class BehavioralChecks(unittest.TestCase):
    def test_denominator_and_inclusive_limits(self):
        accuracy, sample = score([.149, .15, 5, 5.01, np.nan, .4], [1, 1, 1, 1, 1, 0])
        self.assertEqual(accuracy, 2 / 6)
        np.testing.assert_allclose(sample, [.149, .15, 5, 5.01])

    def test_short_latency_is_retained(self):
        shift, _, count = fit_cell(np.r_[.005, np.linspace(.3, .8, 15)])
        self.assertEqual((shift, count), (0, 16))

    def test_weighting_changes_mixture_only(self):
        x = np.random.default_rng(7).rayleigh(.08, 100) + .2
        a = summarize([np.tile(x, 5), x + .6])
        b = summarize([x, np.tile(x + .6, 5)])
        self.assertAlmostEqual(a[0], b[0])
        self.assertGreater(b[1] - a[1], .5)
