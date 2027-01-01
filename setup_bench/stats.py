"""Statistics for paired comparisons. Only the standard library is necessary.

The unit of a comparison is the task. Each task has one value for each arm (the mean of its
repeats). The bootstrap takes a new sample of tasks, because the runs of one task are not
independent.
"""

import math
import os
import random

# The tests of a mutation run can use fewer samples. A real comparison uses the default.
RESAMPLES = int(os.environ.get("SETUP_BENCH_RESAMPLES", "10000"))


# A value that is less than its limit only by a rounding error is at the limit.
ROUNDING = 1e-9


def mean(xs: list) -> float:
    return sum(xs) / len(xs) if xs else 0.0


def sd(xs: list) -> float:
    if len(xs) < 2:
        return 0.0
    m = mean(xs)
    return math.sqrt(sum((x - m) ** 2 for x in xs) / (len(xs) - 1))


def _percentile(sorted_xs: list, q: float) -> float:
    if not sorted_xs:
        return 0.0
    pos = q * (len(sorted_xs) - 1)
    lo = math.floor(pos)
    hi = min(lo + 1, len(sorted_xs) - 1)
    a, b = sorted_xs[lo], sorted_xs[hi]
    if a == b or pos == lo:
        return a
    if math.isinf(b):
        # A value with no limit has no point between it and its neighbor.
        return b
    return a + (b - a) * (pos - lo)


def diff_ci(
    pairs: list, *, level: float = 0.90, seed: int = 1, n: int = RESAMPLES
) -> dict:
    """Mean of (arm - base) for (base, arm) pairs, with a bootstrap confidence interval."""
    diffs = [a - b for b, a in pairs]
    if not diffs:
        return {"n": 0, "mean": 0.0, "lo": 0.0, "hi": 0.0}
    rng = random.Random(seed)
    k = len(diffs)
    means = sorted(sum(rng.choice(diffs) for _ in range(k)) / k for _ in range(n))
    tail = (1 - level) / 2
    return {
        "n": k,
        "mean": mean(diffs),
        "lo": _percentile(means, tail),
        "hi": _percentile(means, 1 - tail),
    }


def ratio_ci(
    pairs: list, *, level: float = 0.90, seed: int = 1, n: int = RESAMPLES
) -> dict:
    """Ratio sum(arm) / sum(base) for (base, arm) pairs, with a bootstrap confidence interval.

    A pair with a base of 0 stays in the sums, because the arm value is real work. A sample
    with a base sum of 0 has no ratio. It counts as the largest value, which is the safe
    side for a gain.
    """
    pairs = list(pairs)
    if not pairs or sum(b for b, _a in pairs) <= 0:
        return {"n": 0, "ratio": 1.0, "lo": 1.0, "hi": 1.0}
    rng = random.Random(seed)
    k = len(pairs)
    ratios = []
    for _ in range(n):
        sample = [pairs[rng.randrange(k)] for _ in range(k)]
        base = sum(b for b, _a in sample)
        ratios.append(sum(a for _b, a in sample) / base if base > 0 else math.inf)
    ratios.sort()
    tail = (1 - level) / 2
    return {
        "n": k,
        "ratio": sum(a for _b, a in pairs) / sum(b for b, _a in pairs),
        "lo": _percentile(ratios, tail),
        "hi": _percentile(ratios, 1 - tail),
    }


def sign_flip_p(pairs: list, *, seed: int = 1, n: int = RESAMPLES) -> float:
    """Two-sided p-value of the paired permutation test for the mean of (arm - base)."""
    diffs = [a - b for b, a in pairs if a != b]
    if not diffs:
        return 1.0
    observed = abs(sum(diffs))
    if len(diffs) <= 14:
        total = 1 << len(diffs)
        hits = 0
        for mask in range(total):
            s = sum(d if mask >> i & 1 else -d for i, d in enumerate(diffs))
            hits += abs(s) >= observed - 1e-12
        return hits / total
    rng = random.Random(seed)
    hits = sum(
        abs(sum(d if rng.random() < 0.5 else -d for d in diffs)) >= observed - 1e-12
        for _ in range(n)
    )
    return (hits + 1) / (n + 1)


def mcnemar_exact(only_base: int, only_arm: int) -> float:
    """Two-sided exact p-value for pass or fail pairs that are different between the arms."""
    n = only_base + only_arm
    if n == 0:
        return 1.0
    k = min(only_base, only_arm)
    p = sum(math.comb(n, i) for i in range(k + 1)) / 2**n
    return min(1.0, 2 * p)
