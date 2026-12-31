"""Tests for the exact values of the statistics."""

import math
import random
import unittest

from setup_bench import stats

STEPS = [0, 10, 20, 30, 40]
# 15 pairs with a difference that is not 0: the permutation test takes random samples.
LOWER_15 = [(1.0, 0.9)] * 15


class Spread(unittest.TestCase):
    def test_two_values_have_a_standard_deviation(self):
        self.assertAlmostEqual(stats.sd([1, 3]), math.sqrt(2))
        self.assertEqual(stats.sd([]), 0.0)


class Percentile(unittest.TestCase):
    def test_an_empty_list_gives_zero(self):
        self.assertEqual(stats._percentile([], 0.5), 0.0)

    def test_a_position_on_a_value_gives_that_value(self):
        self.assertEqual(stats._percentile(STEPS, 0.0), 0)
        self.assertEqual(stats._percentile(STEPS, 0.5), 20)
        self.assertEqual(stats._percentile(STEPS, 1.0), 40)

    def test_a_position_between_two_values_gives_a_point_between_them(self):
        self.assertEqual(stats._percentile(STEPS, 0.375), 15)
        self.assertEqual(stats._percentile(STEPS, 0.875), 35)
        self.assertEqual(stats._percentile(STEPS, 0.3), 12)

    def test_a_value_with_no_limit(self):
        # The position is on the first value, thus the result is that value.
        self.assertEqual(stats._percentile([1.0, math.inf], 0.0), 1.0)
        # A position between a value and a value with no limit gives no limit.
        self.assertEqual(stats._percentile([1.0, math.inf], 0.5), math.inf)


class DiffInterval(unittest.TestCase):
    pairs = ((1.0, 0.5), (0.5, 1.0), (1.0, 0.25), (0.75, 0.5), (0.25, 1.0), (1.0, 0.0))
    # 11 pairs with different values, so that two seeds give two different intervals.
    mixed = tuple((1.0, round(0.07 * i * i % 1.0, 4)) for i in range(1, 12))

    def test_no_pairs(self):
        self.assertEqual(stats.diff_ci([]), {"n": 0, "mean": 0.0, "lo": 0.0, "hi": 0.0})

    def test_a_constant_difference_gives_an_interval_with_no_width(self):
        ci = stats.diff_ci([(1.0, 1.5)] * 4, n=50)
        self.assertEqual((ci["n"], ci["mean"], ci["lo"], ci["hi"]), (4, 0.5, 0.5, 0.5))

    def test_the_limits_are_the_5th_and_the_95th_percentile(self):
        rng = random.Random(7)
        diffs = [a - b for b, a in self.pairs]
        means = sorted(
            sum(rng.choice(diffs) for _ in range(len(diffs))) / len(diffs)
            for _ in range(101)
        )
        ci = stats.diff_ci(self.pairs, seed=7, n=101)
        self.assertEqual(ci["lo"], means[5])
        self.assertEqual(ci["hi"], means[95])
        self.assertLess(means[5], means[20])
        self.assertLess(means[80], means[95])

    def test_the_level_sets_the_limits(self):
        rng = random.Random(7)
        diffs = [a - b for b, a in self.pairs]
        means = sorted(
            sum(rng.choice(diffs) for _ in range(len(diffs))) / len(diffs)
            for _ in range(101)
        )
        ci = stats.diff_ci(self.pairs, level=0.5, seed=7, n=101)
        self.assertEqual((ci["lo"], ci["hi"]), (means[25], means[75]))

    def test_the_default_seed_is_1(self):
        self.assertEqual(
            stats.diff_ci(self.mixed, n=101), stats.diff_ci(self.mixed, seed=1, n=101)
        )
        self.assertNotEqual(
            stats.diff_ci(self.mixed, n=101), stats.diff_ci(self.mixed, seed=2, n=101)
        )


class RatioInterval(unittest.TestCase):
    pairs = ((100, 90), (200, 260), (300, 150), (50, 80), (400, 380), (120, 60))

    def test_no_pairs(self):
        self.assertEqual(
            stats.ratio_ci([]), {"n": 0, "ratio": 1.0, "lo": 1.0, "hi": 1.0}
        )

    def test_a_small_base_sum_is_a_base(self):
        ci = stats.ratio_ci([(0.5, 1.0), (0.5, 1.0)], n=50)
        self.assertEqual((ci["n"], ci["ratio"]), (2, 2.0))
        # Each sample has a base sum of 0.75. That is more than 0, thus it has a ratio.
        ci = stats.ratio_ci([(0.25, 0.5)] * 3, n=50)
        self.assertEqual((ci["lo"], ci["hi"]), (2.0, 2.0))

    def test_the_limits_are_the_5th_and_the_95th_percentile(self):
        rng = random.Random(7)
        k = len(self.pairs)
        ratios = []
        for _ in range(101):
            sample = [self.pairs[rng.randrange(k)] for _ in range(k)]
            ratios.append(sum(a for _b, a in sample) / sum(b for b, _a in sample))
        ratios.sort()
        ci = stats.ratio_ci(self.pairs, seed=7, n=101)
        self.assertEqual((ci["lo"], ci["hi"]), (ratios[5], ratios[95]))
        self.assertLess(ratios[5], ratios[20])
        self.assertLess(ratios[80], ratios[95])

    def test_the_default_seed_is_1(self):
        self.assertEqual(
            stats.ratio_ci(self.pairs, n=101),
            stats.ratio_ci(self.pairs, seed=1, n=101),
        )
        self.assertNotEqual(
            stats.ratio_ci(self.pairs, n=101),
            stats.ratio_ci(self.pairs, seed=2, n=101),
        )


class SignFlip(unittest.TestCase):
    def test_the_exact_value_for_3_pairs(self):
        # The differences are -0.5, 0.5 and -0.75. Their sum is -0.75.
        # 6 of the 8 sign patterns have a sum that is as far from 0.
        pairs = [(1.0, 0.5), (0.5, 1.0), (1.0, 0.25)]
        self.assertEqual(stats.sign_flip_p(pairs), 6 / 8)

    def test_14_pairs_get_the_exact_value(self):
        self.assertEqual(stats.sign_flip_p([(1.0, 0.5)] * 14), 2 / 2**14)

    def test_15_pairs_get_random_samples(self):
        # No sample of 200 has all 15 signs the same, thus the value is 1 of 201.
        self.assertEqual(stats.sign_flip_p(LOWER_15, n=200), 1 / 201)

    def test_a_sample_that_is_as_far_as_the_real_sum_counts(self):
        # 8 differences of 1 and 7 of -1: each sign pattern has a sum of 1 or more.
        pairs = [(0.0, 1.0)] * 8 + [(1.0, 0.0)] * 7
        self.assertEqual(stats.sign_flip_p(pairs, n=200), 1.0)

    def test_the_default_seed_is_1(self):
        pairs = [(0.0, 0.1 * i) for i in range(1, 12)] + [
            (0.3 * i, 0.0) for i in range(1, 6)
        ]
        self.assertEqual(
            stats.sign_flip_p(pairs, n=300), stats.sign_flip_p(pairs, seed=1, n=300)
        )
        self.assertNotEqual(
            stats.sign_flip_p(pairs, n=300), stats.sign_flip_p(pairs, seed=2, n=300)
        )


class McNemar(unittest.TestCase):
    def test_the_value_is_not_more_than_1(self):
        self.assertEqual(stats.mcnemar_exact(1, 1), 1.0)
        self.assertEqual(stats.mcnemar_exact(3, 3), 1.0)

    def test_the_value_for_1_and_6(self):
        # (1 + 7) of the 128 patterns, times 2.
        self.assertEqual(stats.mcnemar_exact(1, 6), 16 / 128)


if __name__ == "__main__":
    unittest.main()
