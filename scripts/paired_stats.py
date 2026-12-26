"""The statistics of docs/evaluation_plan.md: exact McNemar, exact binomial intervals, and a bootstrap over whole people.

Uses only Python and NumPy. tests/check_statistics.py compares the first two with SciPy.
"""

from math import comb

import numpy as np

ALPHA, SAMPLES, SEED = 0.05, 10_000, 42


def mcnemar(only_a, only_b):
    """Two-sided exact p-value from the photos that only one model gets right: twice the smaller tail, at most 1."""
    n = only_a + only_b
    return min(1.0, 2 * sum(comb(n, k) for k in range(min(only_a, only_b) + 1)) / 2**n)


def binomial_interval(right, n):
    """Exact 95% interval (Clopper-Pearson) for `right` of `n`. It treats photos as independent."""

    def at_most(k, p):
        return sum(comb(n, i) * p**i * (1 - p) ** (n - i) for i in range(k + 1))

    def solve(rises):  # Finds where a function of p that turns from False to True does so.
        low, high = 0.0, 1.0
        for _ in range(100):
            middle = (low + high) / 2
            low, high = (low, middle) if rises(middle) else (middle, high)
        return (low + high) / 2

    lower = 0.0 if right == 0 else solve(lambda p: 1 - at_most(right - 1, p) > ALPHA / 2)
    upper = 1.0 if right == n else solve(lambda p: at_most(right, p) < ALPHA / 2)
    return [lower, upper]


def draw_people(count):
    """10,000 samples of whole people, drawn with replacement. Every interval uses these same samples."""
    return np.random.default_rng(SEED).integers(0, count, (SAMPLES, count))


def bootstrap_interval(gained, photos, draws):
    """95% percentile interval of sum(gained) / sum(photos) over the drawn people.

    `gained` holds one whole number per person: correct photos, or for a difference, correct for B minus correct for A.
    """
    gained, photos = np.asarray(gained), np.asarray(photos)
    values = gained[draws].sum(1) / photos[draws].sum(1)
    return [float(v) for v in np.percentile(values, [100 * ALPHA / 2, 100 * (1 - ALPHA / 2)])]


def conclusion(only_a, only_b, difference, interval):
    """The only two conclusions the plan allows. `difference` and `interval` are B minus A."""
    p = mcnemar(only_a, only_b)
    numbers = (f"exact McNemar p = {p:.4f}, difference B minus A = {100 * difference:+.1f} points, "
               f"95% bootstrap interval {100 * interval[0]:+.1f} to {100 * interval[1]:+.1f} points")
    if p < ALPHA and (interval[0] > 0 or interval[1] < 0):
        better, worse = ("B", "A") if difference > 0 else ("A", "B")
        return {"difference_claimed": True,
                "text": f"Model {better} recognised more of these photos than model {worse} ({numbers}). "
                        "This applies to these people and photos only."}
    few = "" if only_a + only_b >= 6 else (f" Only {only_a + only_b} photos were recognised by one model and not by the other, "
                                           "and at least 6 are needed for p < 0.05.")
    return {"difference_claimed": False,
            "text": f"These data cannot separate the two models ({numbers}).{few} This does not show that the models are equal."}
