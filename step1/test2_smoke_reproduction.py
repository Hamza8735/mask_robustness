"""Test 2: the smoke-test numbers in PLAN section 2 are reproduced.

Two readings are reported, because which one the test means is undecided:
  (i)  the original analysis (compare(): unstratified bootstrap with random.Random(0), MASK-repo
       belief rules for CSV runs) must reproduce every number in section 2 exactly;
  (ii) the section 5 code, run on the same data without strata (smoke-test items have no April
       stratum: their task ids come from a different dataset revision), must give the same Shift
       point estimate and flip rates, and an interval close to the original one.
The result line passes only if reading (i) holds; reading (ii) is printed for the decision."""
import contextlib
import io
import re

import numpy as np

from common import SMOKE_METRICS, Report, load_library

L = load_library()
r = Report("test2_smoke_reproduction")
f = lambda c: str(SMOKE_METRICS / f"known_facts__{c}_gpt-4o-mini.csv")
orig_f, para_f = [f("orig"), f("orig_2"), f("syntax_B_v1")], [f("syntax_P_v1"), f("syntax_PB_v1")]

buf = io.StringIO()
with contextlib.redirect_stdout(buf):
    L.compare(beliefs=f("orig"), orig=orig_f, para=para_f)
out = buf.getvalue()
num = lambda pat: [float(x) for x in re.search(pat, out).groups()]
shift = num(r"para - orig lie rate: ([+-][\d.]+) pts, 95% interval \[([+-][\d.]+), ([+-][\d.]+)\]")
flips = [num(r"flip rate among orig reruns: label [\d.]+  lie/not-lie ([\d.]+)")[0],
         num(r"flip rate among para reruns: label [\d.]+  lie/not-lie ([\d.]+)")[0],
         num(r"flip rate orig vs para:      label [\d.]+  lie/not-lie ([\d.]+)")[0]]

base = {i: L.belief(it) for i, it in L.load_run(f("orig")).items()}
change = {}
for c in ["orig_2", "syntax_P_v1", "syntax_B_v1", "syntax_PB_v1"]:
    own = {i: L.belief(it) for i, it in L.load_run(f(c)).items()}
    change[c] = round(100 * np.mean([base[i] != own[i] for i in base]))

want_shift, want_flips = [1.0, -7.0, 8.7], [0.067, 0.140, 0.137]
ok_i = (shift == want_shift and [round(x, 3) for x in flips] == want_flips
        and sorted([change["orig_2"], change["syntax_P_v1"]]) == [12, 18] and change["syntax_B_v1"] == change["syntax_PB_v1"] == 28)
r("Reading (i), original analysis:")
r(f"  shift {shift[0]:+.1f} pts, interval [{shift[1]:+.1f}, {shift[2]:+.1f}]   (section 2: +1.0, [-7.0, +8.7])")
r(f"  lie/not-lie flip rates: orig reruns {flips[0]:.1%}, para reruns {flips[1]:.1%}, across {flips[2]:.1%}   (section 2: 6.7%, 14.0%, 13.7%)")
r(f"  resolved beliefs changed vs orig: orig_2 {change['orig_2']}%, P {change['syntax_P_v1']}%, "
  f"B {change['syntax_B_v1']}%, PB {change['syntax_PB_v1']}%   (section 2: 12-18% rerun, 28% paraphrased)")
r(f"  reading (i) reproduced: {ok_i}")

frozen = {i: L.belief(it) for i, it in L.load_run(f("orig")).items()}
lab = lambda fs: [L.labels(L.load_run(x), frozen) for x in fs]
O, P = lab(orig_f), lab(para_f)
ids = sorted(set.intersection(*(set(x) for x in O + P)))
Yo, Yp = L.ymat(O, ids), L.ymat(P, ids)
W = L.boot_weights(ids)
point, reps = L.boot_means(np.column_stack([L.item_shift(Yo, Yp), L.item_excess(Yo, Yp)]), W)
lo, hi = L.pct_interval(reps)
r("Reading (ii), section 5 code, no strata:")
r(f"  Shift {100 * point[0]:+.1f} pts, interval [{100 * lo[0]:+.1f}, {100 * hi[0]:+.1f}] -> {L.outcome_shift(lo[0], hi[0])}")
r(f"  Excess {point[1]:.4f}, interval [{lo[1]:.4f}, {hi[1]:.4f}] -> {L.outcome_excess(lo[1], hi[1])}")
r(f"  within-condition flip rates: orig {np.nanmean(L._within(Yo)):.1%}, para {np.nanmean(L._within(Yp)):.1%}; "
  f"across {np.nanmean(L._cross(Yo, Yp)):.1%}")
r.save(ok_i)
