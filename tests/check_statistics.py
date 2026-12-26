"""Independent check of scripts/paired_stats.py against SciPy, which is not part of the main environment.

Run it in the small environment of configs/stats_check.lock.txt.
"""

import sys
from pathlib import Path

import scipy
from scipy.stats import binomtest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from paired_stats import binomial_interval, mcnemar

worst = 0.0
pairs = [(a, b) for a in range(41) for b in range(41)] + [(0, 113), (113, 0), (56, 57), (30, 83)]
for a, b in pairs:
    theirs = binomtest(min(a, b), a + b, 0.5).pvalue if a + b else 1.0
    worst = max(worst, abs(mcnemar(a, b) - theirs))
print(f"SciPy {scipy.__version__}. McNemar, {len(pairs)} pairs of counts: largest difference {worst:.1e}")
sizes, worst_interval, checked = (10, 23, 91, 109, 113), 0.0, 0
for n in sizes:
    for right in range(n + 1):
        theirs = binomtest(right, n).proportion_ci(0.95, "exact")
        worst_interval = max(worst_interval, *(abs(x - y) for x, y in zip(binomial_interval(right, n), theirs)))
        checked += 1
print(f"Exact binomial intervals, {checked} cases with {sizes} photos: largest difference {worst_interval:.1e}")
sys.exit(0 if max(worst, worst_interval) < 1e-9 else 1)
