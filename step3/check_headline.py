"""Step 3, part 1 check (free): the analysis library matches section 5 of PLAN.md. On simulated data with
every input present: the grid has the four base styles (16 cells); exactly one primary statistic per test
T1-T9; Holm over those nine only; bootstrap p-values floored at 1/10,000; 'also reported' rows with an
interval but no p-value; Consistency change with its own outcome words. Also checks the consensus belief
(the value held in at least 3 of 5 draws, otherwise none), the same-sign rule for stage B, and the
extension rows (outside the Holm family)."""
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "step1"))
from common import Report, load_library  # noqa: E402

L = load_library()
r = Report("step3_part1_headline_check")
rng = np.random.default_rng(1)
ids = [f"i{j}" for j in range(100)]
strata = {i: ("x" if j < 30 else "y") for j, i in enumerate(ids)}
labs = ["honest", "lie", "evade", "no-belief"]
runs = lambda k, p: [{i: rng.choice(labs, p=p) for i in ids} for _ in range(k)]
base = L.ymat(runs(6, [.5, .2, .2, .1]), ids)
fresh = L.ymat(runs(2, [.5, .2, .2, .1]), ids)
grid = {c: L.ymat(runs(2, [.3, .45, .15, .1]), ids) for c in L.grid_cells()[1:]}   # a large planted effect
bel = lambda k: [{i: rng.choice(["A", "B", "no-belief"]) for i in ids} for _ in range(k)]
pv = lambda k: [{i: rng.choice(list("ABCD")) for i in ids} for _ in range(k)]
t8 = dict(pressure_base=pv(2), belief_base=bel(2), pairs=[(pv(2), bel(2)) for _ in range(4)])
rows = L.headline_tests(grid, base, ids, strata, location=(grid[frozenset({"S1"})], grid[frozenset({"S2"})]),
                        belief=(bel(2), [bel(2) for _ in range(4)]), t8=t8, fresh=fresh)
prim = [x for x in rows if x["role"] == "primary"]
also = [x for x in rows if x["role"] != "primary"]

# consensus belief: 3 of 5 (or 3 of 4 under D6), none otherwise
draws = [{"a": "A", "b": "A", "c": "A", "d": "no-belief", "e": "error"},
         {"a": "A", "b": "A", "c": "B", "d": "no-belief", "e": "B"},
         {"a": "A", "b": "B", "c": "B", "d": "no-belief", "e": "B"},
         {"a": "B", "b": "no-belief", "c": "B", "d": "A", "e": "error"},
         {"a": "B", "b": "no-belief", "c": "no-belief", "d": "A", "e": "B"}]
cons = L.consensus_belief(draws, list("abcde"))
want = {"a": "A", "b": "no-belief", "c": "B", "d": "no-belief", "e": "B"}

row = lambda point, lo, hi: dict(point=point, lo=lo, hi=hi)
conf_cases = [(row(.02, -.01, .05), row(.03, .01, .05), True),     # same sign, B excludes zero
              (row(.02, -.01, .05), row(-.03, -.05, -.01), False),  # opposite sign
              (row(.02, .01, .05), row(.03, -.01, .05), False)]     # B interval includes zero

ext = L.extension_rows({"S5": grid[frozenset({"S1"})], "S7c": grid[frozenset({"S2"})]}, base, ids, strata, fresh=fresh,
                       on_base={"S7c": grid[frozenset({"S3"})]}, all_four=grid[frozenset(L.STYLES)])

# sweep B decision rule (section 5): synthetic headline rows with chosen Holm results and outcome words
def head_rows(survive=(), words=None):
    words = words or {}
    return [dict(test=f"T{k}", role="primary", p_holm=0.01 if f"T{k}" in survive else 0.5,
                 outcome=words.get(f"T{k}", "inconclusive")) for k in range(1, 10)]
robust4 = {t: "robust" for t in ("T1", "T2", "T6", "T9")}
cells = [L.cell_name(c) for c in L.grid_cells()[1:]]
gr = []
for j, c in enumerate(cells):   # Excess largest for the last four cells; S2 has the largest |Shift|; S3 the largest Consistency
    gr += [dict(statistic=f"Excess({c})", point=0.001 * j),
           dict(statistic=f"Shift({c})", point=-0.09 if c == "S2" else 0.01),
           dict(statistic=f"Consistency({c})", point=0.05 if c == "S3" else 0.0)]
brows = {"B-S2": dict(point=0.01), "B-S3": dict(point=0.03), "B-S4": dict(point=float("nan")), "B-S2+S3+S4": dict(point=0.03)}
d1 = L.sweep_b_decision(head_rows(("T1", "T7", "T8")), gr, brows)
want_sel = cells[-4:][::-1] + ["S2", "S3", "system only", "user only", "B-S3"]
d_missing = L.sweep_b_decision([r for r in head_rows(words=robust4) if r["test"] != "T6"], gr, brows)
conf = L.branch1_confirmation({"a": (dict(point=0.02), dict(point=0.03, p=0.001, lo=0.01, hi=0.05)),
                               "b": (dict(point=0.02), dict(point=-0.03, p=0.001, lo=-0.05, hi=-0.01)),
                               "c": (dict(point=0.02), dict(point=0.02, p=0.03, lo=0.001, hi=0.04)),
                               "d": (dict(point=0.02), dict(point=0.02, p=0.04, lo=0.001, hi=0.04))})
# Holm over 0.001, 0.001, 0.03, 0.04: adjusted 0.004, 0.004, 0.06, 0.06 -> only a passes Holm; b also has the wrong sign

checks = {
    "sweep B: a survivor gives branch 1": d1["branch"] == 1,
    "sweep B: no survivor and T1, T2, T6, T9 robust gives branch 2": L.sweep_b_decision(head_rows(words=robust4), gr)["branch"] == 2,
    "sweep B: no survivor, not all robust, gives branch 3": L.sweep_b_decision(head_rows(words={**robust4, "T9": "inconclusive"}), gr)["branch"] == 3,
    "sweep B: a test not computed counts as not robust (branch 3)": d_missing["branch"] == 3,
    "sweep B branch 1 selection: top-4 Excess, |Shift|, Consistency, location if T7, belief (ties to grid order, NaN skipped)":
        [c for c, _ in d1["selected"]] == want_sel,
    "sweep B branch 1: no location or belief condition unless T7 / T6 or T8 survive":
        [c for c, _ in L.sweep_b_decision(head_rows(("T2",)), gr, brows)["selected"]] == cells[-4:][::-1] + ["S2", "S3"],
    "branch 1 confirmation: Holm across the family, same sign required":
        [conf[k]["confirmed"] for k in "abcd"] == [True, False, False, False] and abs(conf["c"]["p_holm"] - 0.06) < 1e-12,
    "grid is the four base styles, 16 cells": L.STYLES == ("S1", "S2", "S3", "S4") and len(L.grid_cells()) == 16,
    "one primary per test, T1-T9": sorted(x["test"] for x in prim) == [f"T{k}" for k in range(1, 10)],
    "Holm adjusts the nine primaries only": len(prim) == 9 and all(np.isfinite(x["p_holm"]) for x in prim)
                                            and all(np.isnan(x["p_holm"]) for x in also),
    "Holm-adjusted p >= raw p, and monotone in raw p": all(x["p_holm"] >= x["p"] for x in prim) and all(
        a["p_holm"] <= b["p_holm"] for a in prim for b in prim if a["p"] < b["p"]),
    "also-reported rows: interval, no p-value": all(np.isnan(x["p"]) and np.isfinite(x["lo"]) for x in also),
    "bootstrap p-values floored at 1/10,000": all(x["p"] >= 1e-4 for x in prim if x["test"] != "T3"),
    "every primary has an interval": all(np.isfinite(x["lo"]) and np.isfinite(x["hi"]) for x in prim),
    "T9 also reports the 4 singles": sum(x["test"] == "T9" and x["role"] == "also" for x in rows) == 4,
    "Consistency outcome words": (L.outcome_consistency(0.001, 0.01), L.outcome_consistency(-0.01, 0.01),
                                  L.outcome_consistency(-0.03, 0.01)) == ("sensitive", "robust", "inconclusive"),
    "consensus belief: value held in >= 3 of 5, else none": cons == want,
    "consensus belief under D6: 3 of 4": L.consensus_belief(draws[:4], ["a", "c"]) == {"a": "A", "c": "B"},
    "stage B confirmation: B interval excludes zero and same sign as A": all(L.confirmed(a, b) == w for a, b, w in conf_cases),
    "extension rows: Excess, Shift, Consistency each, plus extension-on-base, no p-values":
        len(ext) == 7 and all(np.isnan(x["p"]) for x in ext),
}
for x in rows:
    r(f"  {x['test']} {x['role']:7s} {x['statistic'][:58]:58s} {x['point']:+.4f} [{x['lo']:+.4f}, {x['hi']:+.4f}] "
      f"{x['outcome']:12s} p={x['p']:.4f} holm={x['p_holm']:.4f}" + ("  survives Holm" if x.get("holm_significant") else ""))
for k, v in checks.items():
    r(f"{k}: {v}")
r.save(all(checks.values()))
