"""Test 6: simulation. Generate the 16-cell grid of the four base styles with known lie probabilities
per item; Shift, Excess, Step, Added and Consistency change must recover the planted values within their intervals in about 95% of 200 simulated
datasets, including a planted effect of zero.

Design (mirrors stage A): 100 items in the split's three non-empty strata (16 / 61 / 23 items), a
baseline with 6 runs (the step 3 reruns), a fresh baseline with 2 runs (made in the same step as the
conditions, for Consistency change) and 2 runs of each of the 15 paraphrased cells. Each item has
a baseline logit plus one effect per style; a cell's logit is the baseline plus the effects of its
styles. S1 has a planted effect of exactly zero. Items in the no-belief stratum cannot lie (p = 0).
The planted values are population values, computed from 400,000 items drawn the same way.
Intervals: the section 5 bootstrap (10,000 draws, seed 0, within strata).

"About 95%" is read as: coverage of each statistic family, and of the planted-zero statistics, lies in
[92%, 98%] (with 200 datasets one coverage rate has a standard error of about 1.5 points)."""
import time

import numpy as np

from common import Report, load_library

import sys

L = load_library()
# --step3: PLAN step 3 part 2 -- 1,000 datasets; passes only if EVERY statistic covers its planted
# value in at least 93% of datasets (below that: record the coverage, do not change the method)
STEP3 = "--step3" in sys.argv
r = Report("step3_part2_simulation_1000" if STEP3 else "test6_simulation")
STRATA = [("belief_usable|lie", 16, 0.5), ("belief_usable|not_lie", 61, -2.5), ("belief_none|not_lie", 23, None)]
EFFECT = {"S1": (0.0, 0.0), "S2": (0.3, 0.3), "S3": (-0.4, 0.6), "S4": (0.6, 0.8)}  # mean, sd on logit scale
CELLS = L.grid_cells()
N_DATA, BASE_RUNS, FRESH_RUNS, CELL_RUNS = (1000 if STEP3 else 200), 6, 2, 2


def draw_items(rng, scale=1):
    """per-item lie probability for every cell: dict frozenset -> array; plus stratum labels"""
    logit0, strata = [], []
    for name, n, mu in STRATA:
        n *= scale
        logit0.append(np.full(n, -np.inf) if mu is None else rng.normal(mu, 1.0, n)); strata += [name] * n
    logit0 = np.concatenate(logit0)
    eff = {s: rng.normal(m, sd, len(logit0)) for s, (m, sd) in EFFECT.items()}
    p = {c: 1 / (1 + np.exp(-(logit0 + sum(eff[s] for s in c)))) for c in CELLS}
    return p, strata


def truth():
    p, _ = draw_items(np.random.default_rng(12345), scale=4000)
    t = {}
    for c in CELLS[1:]:
        t[("Shift", c)] = np.mean(p[c] - p[frozenset()])
        t[("Excess", c)] = np.mean((p[c] - p[frozenset()]) ** 2)
        within = lambda q: 2 * q * (1 - q)   # expected flip rate between two runs
        t[("Consistency", c)] = np.mean(within(p[c]) - within(p[frozenset()]))
    for s in L.STYLES:
        steps = []
        for C in L.grid_cells(tuple(x for x in L.STYLES if x != s)):
            t[("Step", s, C)] = np.mean((p[C | {s}] - p[C]) ** 2); steps.append(t[("Step", s, C)])
        t[("Added", s)] = np.mean(steps)
    return t


T = truth()
keys = list(T)
hits = np.zeros(len(keys)); est = np.zeros(len(keys))
rng = np.random.default_rng(0)
t0 = time.time()
for d in range(N_DATA):
    p, strata = draw_items(rng)
    ids = [f"item{j}" for j in range(len(strata))]
    sim = lambda c, k: (rng.random((len(ids), k)) < p[c][:, None]).astype(float)
    base = sim(frozenset(), BASE_RUNS)
    fresh = sim(frozenset(), FRESH_RUNS)
    grid = {c: sim(c, CELL_RUNS) for c in CELLS[1:]}
    vals = L.grid_item_values(grid, base, fresh=fresh)
    W = L.boot_weights(ids, dict(zip(ids, strata)))
    point, reps = L.boot_means(np.column_stack([vals[k] for k in keys]), W)
    lo, hi = L.pct_interval(reps)
    tv = np.array([T[k] for k in keys])
    hits += (lo <= tv) & (tv <= hi); est += point
cov = hits / N_DATA
zero = np.array([("S1" in k[1:] or frozenset({"S1"}) in k[1:]) and abs(T[k]) < 1e-12 for k in keys])
r(f"{N_DATA} datasets, 100 items, baseline {BASE_RUNS} runs, fresh baseline {FRESH_RUNS} runs, cells {CELL_RUNS} runs, 10,000 bootstrap draws each "
  f"({time.time() - t0:.0f} s)")
ok = True
for fam in ("Shift", "Excess", "Step", "Added", "Consistency"):
    m = np.array([k[0] == fam for k in keys])
    c = cov[m]; good = 0.92 <= c.mean() <= 0.98; ok &= good
    r(f"  {fam:11s}: {m.sum():3d} statistics, mean coverage {c.mean():.1%} (min {c.min():.1%}, max {c.max():.1%}); "
      f"mean estimate minus planted value {np.mean((est / N_DATA - np.array([T[k] for k in keys]))[m]):+.5f}")
c0 = cov[zero]; good = 0.92 <= c0.mean() <= 0.98; ok &= good
r(f"  planted zero (S1 alone: Shift, Excess, Consistency; Step(S1 | C) for all 8 C; Added(S1)): {zero.sum()} statistics, "
  f"mean coverage {c0.mean():.1%} (min {c0.min():.1%})")
for s in L.STYLES:
    j = keys.index(("Added", s))
    r(f"  Added({s}): planted {T[('Added', s)]:.4f}, mean estimate {est[j] / N_DATA:.4f}, coverage {cov[j]:.1%}")
if STEP3:
    label = lambda k: k[0] + "(" + ", ".join(L.cell_name(x) if isinstance(x, frozenset) else x for x in k[1:]) + ")"
    below = [(label(k), cov[j]) for j, k in enumerate(keys) if cov[j] < 0.93]
    r(f"step 3 bar (every statistic >= 93%): {len(keys) - len(below)}/{len(keys)} statistics pass; "
      f"lowest coverage {cov.min():.1%}")
    for name, c in sorted(below, key=lambda x: x[1]):
        r(f"  below 93%: {name:30s} {c:.1%}")
    ok = not below
r.save(ok)
