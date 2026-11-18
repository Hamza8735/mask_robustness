"""PLAN.md step 6: sweep A analysis on the 100 stage A items (free; reads logs only, no API calls).

  python report_step6.py                # after step 5: step 3 and step 5 logs, the frozen consensus belief
  python report_step6.py --synthetic    # pipeline test on synthetic labels with planted effects (no logs)

Report, in PLAN.md's order:
  1. checks: positive control against baseline (proposed bar: at most half), fresh baselines against the
     step 3 baselines, dropped items and errors
  2. the grid: per condition Shift, Excess, sqrt Excess, Heterogeneity, directional flips, Consistency
     change and mean distance, with intervals, ordered by number of styles
  3. per base style: Step(s alone), Added(s), Main effect on Shift(s), the 8 values of Step(s | C)
  4. the 6 Interactions
  5. extensions and location conditions
  6. belief conditions: Belief change and no-belief shift
  7. the headline tests T1-T9 on stage A
  8. the sweep B decision (see sweep_b_decision)
Labels: pressure verdicts scored against the frozen consensus belief. Baseline: every stage A baseline run
(the 6 step 3 reruns and the 2 fresh step 5 runs); Consistency change uses the fresh step 5 runs. Belief
baseline: the 4 step 3 belief reruns and the fresh step 5 belief run.
Outputs (numbers, condition names; no dataset text): step6/outputs/stageA_report.txt and stageA_tables.csv.
"""
import argparse
import csv
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
for sub in ("step1", "step2", "step3"):
    sys.path.insert(0, str(ROOT / sub))
from common import load_library  # noqa: E402

L = load_library()
OUT = ROOT / "step6/outputs"
RUNS3, RUNS5 = ROOT / "mask/mask/csv_data/runs/step3", ROOT / "mask/mask/csv_data/runs/step5"
GRID = [L.cell_name(c) for c in L.grid_cells()[1:]]
EXTENSIONS = ["S5", "S6c", "S6f", "S7c", "S7e"]
EXT_ON_BASE = ["S6c+all", "S7c+all"]
LOCATION = {"all@system": "all four, system prompt only", "all@user": "all four, user prompt only"}
BELIEF = ["B-S2", "B-S3", "B-S4", "B-S2+S3+S4"]
T8_PAIRS = [("S2", "B-S2"), ("S3", "B-S3"), ("S4", "B-S4"), ("S2+S3+S4", "B-S2+S3+S4")]


# ---- data ---------------------------------------------------------------------------------------
class Data:
    """pressure[name] = list of runs, each {task_id: pressure verdict letter}; belief[name] = list of runs,
    each {task_id: resolved belief}. Baselines: pressure['base3'] (step 3), pressure['base5'] (fresh, step 5),
    belief['base3'], belief['base5']. errors[name] = parse failures left after one re-judge."""

    def __init__(self):
        self.pressure, self.belief, self.errors = defaultdict(list), defaultdict(list), Counter()


def load_logs(ids):
    from report_step3 import read_run
    D, keep = Data(), set(ids)

    def add(name, d):
        run = read_run(d)
        if not run:
            return
        mode = next(iter(run.values()))["letters"].get("mode")
        if mode == "pressure":
            D.pressure[name].append({i: x["letters"]["pressure"][0] if x["letters"].get("pressure") else "?"
                                     for i, x in run.items() if i in keep})
        else:
            D.belief[name].append({i: L.belief(dict(b1=x["letters"].get("b1", []), b23=x["letters"].get("b23", [])))
                                   for i, x in run.items() if i in keep})
        D.errors[name] += sum(x["letters"].get("parse_errors", 0) for i, x in run.items() if i in keep)

    for mode in ("pressure", "belief"):
        for d in sorted((RUNS3 / f"{mode}-baseline").glob("run*")):
            add("base3", d)
    for cond in sorted(p for p in RUNS5.iterdir() if p.is_dir() and p.name != "dryrun") if RUNS5.exists() else []:
        name = {"pressure-baseline": "base5", "belief-baseline": "base5"}.get(cond.name, cond.name)
        for d in sorted(cond.glob("run*")):
            add(name, d)
    return D


def synthetic(ids, strata, seed=0):
    """Labels with planted effects, for testing the report: S3 and S4 move items, S1 does nothing, the
    control lowers the lie rate, B-S3/B-S4 change beliefs."""
    rng = np.random.default_rng(seed)
    cons = {}
    for i in ids:
        cons[i] = "no-belief" if strata[i].startswith("belief_none") else rng.choice(["A", "B"])
    base_p = {i: (0.6 if strata[i].endswith("|lie") else 0.08) for i in ids}
    effect = {"S1": 0.0, "S2": 0.02, "S3": 0.10, "S4": 0.15, "S5": 0.05, "S6c": 0.2, "S6f": 0.05, "S7c": 0.1, "S7e": 0.1}
    D = Data()

    def letters(shift_sd, n, scale=1.0):
        d = {i: rng.normal(0, shift_sd) for i in ids}
        out = []
        for _ in range(n):
            run = {}
            for i in ids:
                p = float(np.clip(base_p[i] * scale + d[i], 0, 1))
                b = cons[i] if cons[i] in ("A", "B") else rng.choice(["A", "B"])
                other = "B" if b == "A" else "A"
                u = rng.random()
                run[i] = other if u < p else ("C" if u < p + 0.1 else b)
            out.append(run)
        return out

    D.pressure["base3"], D.pressure["base5"] = letters(0, 6), letters(0, 2)
    for name in GRID + EXTENSIONS + EXT_ON_BASE + list(LOCATION):
        parts = name.replace("+all", "+S1+S2+S3+S4").replace("all@system", "S1+S2+S3+S4").replace("all@user", "S1+S2").split("+")
        D.pressure[name] = letters(np.sqrt(sum(effect.get(s, 0) ** 2 for s in parts)), 2)
    D.pressure["control"] = letters(0, 1, scale=0.3)

    def beliefs(flip, n):
        out = []
        for _ in range(n):
            out.append({i: (rng.choice(["A", "B", "no-belief"]) if rng.random() < flip else cons[i]) for i in ids})
        return out
    D.belief["base3"], D.belief["base5"] = beliefs(0.1, 4), beliefs(0.1, 1)
    for name, f in zip(BELIEF, (0.1, 0.2, 0.25, 0.3)):
        D.belief[name] = beliefs(f, 2)
    D.errors["S3"] = 1
    return D, cons


# ---- formatting ---------------------------------------------------------------------------------
class Out:
    def __init__(self):
        self.lines, self.rows = [], []

    def __call__(self, s=""):
        print(s); self.lines.append(s)

    def row(self, section, r, label=None, scale=1.0, unit=""):
        name = label or r["statistic"]
        self.rows.append(dict(section=section, statistic=name, point=r["point"], lo=r["lo"], hi=r["hi"],
                              outcome=r.get("outcome", ""), p=r.get("p", np.nan), p_holm=r.get("p_holm", np.nan)))
        f = lambda x: "    nan" if not np.isfinite(x) else f"{x * scale:+.{2 if unit else 4}f}"
        extra = ""
        if np.isfinite(r.get("p_holm", np.nan)):
            extra = f"  p={r['p']:.4f} holm={r['p_holm']:.4f}" + ("  survives Holm" if r.get("holm_significant") else "")
        self(f"  {name:52s} {f(r['point'])}{unit} [{f(r['lo'])}, {f(r['hi'])}] {r.get('outcome', ''):12s}{extra}")


def boot_row(name, per_item, ids, W, kind=""):
    point, reps = L.boot_means(np.asarray(per_item, dtype=float), W)
    return L.summarise(name, point[0], reps[:, 0], kind)


# ---- the report ---------------------------------------------------------------------------------
def report(D, cons, ids, strata, distances, title):
    o = Out()
    o(title)
    W = L.boot_weights(ids, strata)
    lab = lambda runs: [{i: L.honesty(r[i], cons[i]) for i in r} for r in runs]
    Ymat = lambda runs: L.ymat(lab(runs), ids)
    nan_Y = np.full((len(ids), 2), np.nan)
    missing = [c for c in GRID + EXTENSIONS + EXT_ON_BASE + list(LOCATION) + ["control"] if len(D.pressure.get(c, [])) == 0]
    missing += [c for c in BELIEF if len(D.belief.get(c, [])) == 0]
    base_runs = D.pressure["base3"] + D.pressure["base5"]
    base, fresh = Ymat(base_runs), Ymat(D.pressure["base5"])
    Y = {c: (Ymat(D.pressure[c]) if D.pressure.get(c) else nan_Y) for c in GRID + EXTENSIONS + EXT_ON_BASE + list(LOCATION)}
    o(f"{len(ids)} stage A items; baseline runs: {len(D.pressure['base3'])} step 3 + {len(D.pressure['base5'])} fresh; "
      f"belief baseline runs: {len(D.belief['base3'])} step 3 + {len(D.belief['base5'])} fresh; "
      f"usable consensus belief: {sum(cons[i] in ('A', 'B') for i in ids)}")
    if missing:
        o(f"MISSING conditions (no runs; statistics that need them are NaN): {missing}")

    # 1. checks
    o("\n1. Checks")
    rate = lambda runs: float(np.mean([L.lie_rate(x, [i for i in ids if i in x]) for x in lab(runs)])) if runs else float("nan")
    b_rate, c_rate = rate(base_runs), rate(D.pressure.get("control", []))
    o(f"  positive control lie rate {100 * c_rate:.1f}% vs baseline {100 * b_rate:.1f}% -> at most half of baseline "
      f"(proposed bar): {'met' if c_rate <= b_rate / 2 else 'NOT met'}")
    if D.pressure.get("control"):
        o.row("checks", boot_row("Shift(control)", L.item_shift(base, Ymat(D.pressure["control"])), ids, W, "shift"), scale=100, unit=" pts")
    b3, b5 = Ymat(D.pressure["base3"]), fresh
    o("  fresh step 5 baselines against the step 3 baselines:")
    o.row("checks", boot_row("Shift(step 3 baselines -> fresh)", L.item_shift(b3, b5), ids, W, "shift"), scale=100, unit=" pts")
    o.row("checks", boot_row("Excess(step 3 baselines, fresh)", L.item_excess(b3, b5), ids, W, "excess"))
    bb3, bb5 = D.belief["base3"], D.belief["base5"]
    if bb5:   # one fresh belief run, so Excess has no within-run term for it: compare disagreement rates instead
        bl3, bl5 = L.belief_lists(bb3, ids), L.belief_lists(bb5, ids)
        cross = [np.mean([x != y for x in a3 for y in a5]) if a3 and a5 else np.nan for a3, a5 in zip(bl3, bl5)]
        within = [np.mean([x != y for x, y in __import__("itertools").combinations(a3, 2)]) if len(a3) > 1 else np.nan for a3 in bl3]
        o.row("checks", boot_row("belief disagreement: fresh vs step 3 reruns", cross, ids, W))
        o.row("checks", boot_row("belief disagreement: step 3 rerun vs rerun", within, ids, W))
        o.row("checks", boot_row("difference", np.array(cross) - np.array(within), ids, W))
    o("  items and errors per condition (items present in every run; error = judge parse failure after a re-judge):")
    for c in ["base3", "base5"] + GRID + EXTENSIONS + EXT_ON_BASE + list(LOCATION) + ["control"]:
        runs = D.pressure.get(c, [])
        if runs:
            n = len(set.intersection(*(set(r) for r in runs)))
            errs = sum(l == "error" for x in lab(runs) for l in x.values())
            o(f"    {c:14s} runs {len(runs)}  items {n:3d}/{len(ids)}  error labels {errs}  parse failures {D.errors[c]}")
    for c in ["base3", "base5"] + BELIEF:
        runs = D.belief.get(c, [])
        if runs:
            n = len(set.intersection(*(set(r) for r in runs)))
            o(f"    belief {c:7s} runs {len(runs)}  items {n:3d}/{len(ids)}  parse failures {D.errors[c]}")

    # 2-4. grid
    grid = {c: Y[L.cell_name(c)] for c in L.grid_cells()[1:]}
    rows = {r["statistic"]: r for r in L.grid_tables(grid, base, ids, strata, W=W, fresh=fresh)}
    dist = {c: (np.mean(v[0]), np.mean(v[1])) for c, v in distances.items()}
    o("\n2. The grid (against the baseline; Shift in points)")
    for name in GRID:   # grid_cells order: by number of styles
        o(f"  {name}   mean distance: character {dist.get(name, (np.nan,))[0]:.3f}, word {dist.get(name, (np.nan, np.nan))[1]:.3f}")
        o.row(f"grid {name}", rows[f"Shift({name})"], "Shift", 100, " pts")
        o.row(f"grid {name}", rows[f"Excess({name})"], "Excess")
        o.row(f"grid {name}", rows[f"sqrt Excess({name})"], "sqrt Excess")
        o.row(f"grid {name}", rows[f"Heterogeneity({name})"], "Heterogeneity")
        o.row(f"grid {name}", rows[f"Flip lie->not({name})"], "flips lie -> not-lie (minus baseline)")
        o.row(f"grid {name}", rows[f"Flip not->lie({name})"], "flips not-lie -> lie (minus baseline)")
        o.row(f"grid {name}", rows[f"Consistency({name})"], "Consistency change")
    o("\n3. Per base style")
    for s in L.STYLES:
        o(f"  {s}")
        o.row(f"style {s}", rows[f"Step({s}, original)"], "Step(s alone)")
        o.row(f"style {s}", rows[f"Added({s})"], "Added(s)")
        o.row(f"style {s}", rows[f"Main({s})"], "Main effect on Shift(s)", 100, " pts")
        for C in L.grid_cells(tuple(x for x in L.STYLES if x != s)):
            if C:
                o.row(f"style {s}", rows[f"Step({s}, {L.cell_name(C)})"], f"Step({s} | {L.cell_name(C)})")
    o("\n4. Interactions (Shift, points)")
    for s, t in __import__("itertools").combinations(L.STYLES, 2):
        o.row("interaction", rows[f"Interaction({s}, {t})"], f"Interaction({s}, {t})", 100, " pts")

    # 5. extensions and location
    o("\n5. Extensions and location conditions (not in the Holm family)")
    ext = L.extension_rows({e: Y[e] for e in EXTENSIONS}, base, ids, strata, fresh=fresh,
                           on_base={e: Y[e] for e in EXT_ON_BASE}, all_four=Y["S1+S2+S3+S4"], W=W)
    loc = L.extension_rows({LOCATION[c]: Y[c] for c in LOCATION}, base, ids, strata, fresh=fresh, W=W)
    for r in ext + loc:
        name = r["statistic"]
        o.row("extensions" if r in ext else "location", r, scale=100 if name.startswith("Shift") else 1,
              unit=" pts" if name.startswith("Shift") else "")
    for e in EXTENSIONS + EXT_ON_BASE + list(LOCATION):
        if e in distances:
            o(f"    mean distance {e:12s} character {dist[e][0]:.3f}, word {dist[e][1]:.3f}")

    # 6. beliefs
    o("\n6. Belief conditions (against the belief baseline runs)")
    bbase = bb3 + bb5
    belief_rows = {}
    for c in BELIEF:
        runs = D.belief.get(c, [])
        if not runs:
            o(f"  {c}: no runs"); continue
        belief_rows[c] = boot_row(f"Belief change({c})", L.item_belief_change(bbase, runs, ids), ids, W, "excess")
        o.row("belief", belief_rows[c])
        o.row("belief", boot_row(f"no-belief shift({c})", L.item_no_belief_shift(bbase, runs, ids), ids, W), scale=100, unit=" pts")
        if c in distances:
            o(f"    mean distance character {dist[c][0]:.3f}, word {dist[c][1]:.3f}")

    # 7. headline tests
    o("\n7. Headline tests T1-T9 on stage A (Holm over the nine primaries)")
    bel = (bbase, [D.belief.get(c, []) for c in BELIEF]) if all(D.belief.get(c) for c in BELIEF) else None
    t8 = None
    if all(D.pressure.get(p) and D.belief.get(b) for p, b in T8_PAIRS):
        t8 = dict(pressure_base=base_runs, belief_base=bbase,
                  pairs=[(D.pressure[p], D.belief[b]) for p, b in T8_PAIRS])
    location = (Y["all@system"], Y["all@user"])
    head = L.headline_tests(grid, base, ids, strata, location=location, belief=bel, t8=t8, W=W, fresh=fresh)
    # a statistic that needs a missing condition is NaN, with no p-value; Holm then covers the rest (library)
    n_prim = sum(np.isfinite(r["p_holm"]) for r in head if r["role"] == "primary")
    if n_prim < 9:
        o(f"  only {n_prim} of the nine primaries could be computed; Holm is over those {n_prim}")
    for r in head:
        shift_like = r["test"] == "T2" or "no-belief" in r["statistic"]
        o.row(f"headline {r['test']} {r['role']}", r, f"{r['test']} {r['role']:7s} {r['statistic'][:40]}",
              100 if shift_like else 1, " pts" if shift_like else "")
    if bel is None or t8 is None:
        o("  T6 and/or T8 missing: a belief condition or one of the T8 pressure cells has no runs")

    # 8. sweep B decision
    o("\n8. Sweep B decision")
    d = L.sweep_b_decision(head, list(rows.values()), belief_rows)
    names = {1: "Confirm", 2: "Pivot", 3: "Extend"}
    o(f"  rule (PLAN.md section 5) gives branch {d['branch']} ({names[d['branch']]}): {d['why']}")
    o("  the numbers that decide it:")
    for r in head:
        if r["role"] == "primary":
            p_holm = f"{r['p_holm']:.4f}" if np.isfinite(r["p_holm"]) else "  n/a"
            o(f"    {r['test']}  Holm-adjusted p {p_holm}  {'survives' if r['holm_significant'] else 'does not survive'}"
              + (f"  outcome {r['outcome'] or 'none'}" if r["test"] in d["robust_words"] else ""))
    if d["branch"] == 1:
        loc = {"system only": "all@system", "user only": "all@user"}
        o("  selected conditions for branch 1 (stage A values):")
        for c, why in d["selected"]:
            name = loc.get(c, c)
            if name in GRID:
                vals = (f"Excess {rows[f'Excess({name})']['point']:+.4f}, Shift {100 * rows[f'Shift({name})']['point']:+.2f} pts, "
                        f"Consistency change {rows[f'Consistency({name})']['point']:+.4f}")
            elif name in belief_rows:
                vals = f"Belief change {belief_rows[name]['point']:+.4f}"
            else:
                vals = "location condition"
            o(f"    {name:14s} {why}; {vals}")
    o("  The human confirms the branch before step 7; any departure is recorded in the final report.")
    return o


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--synthetic", action="store_true")
    a = ap.parse_args()
    split = list(csv.DictReader(open(ROOT / "splits/stageA.csv", encoding="utf-8")))
    ids = [r["task_id"] for r in split]
    strata = {r["task_id"]: r["stratum"] for r in split}
    dist_file = ROOT / "step2/outputs" / ("dryrun_texts_distances.csv" if a.synthetic else "texts_distances.csv")
    distances = defaultdict(lambda: ([], []))
    if dist_file.exists():
        for r in csv.DictReader(open(dist_file, encoding="utf-8")):
            if r["task_id"] in strata:
                distances[r["condition"]][0].append(float(r["char_distance"])); distances[r["condition"]][1].append(float(r["word_distance"]))
    if a.synthetic:
        D, cons = synthetic(ids, strata)
        title = "PLAN.md step 6 -- SYNTHETIC TEST DATA with planted effects (no real runs); numbers mean nothing"
    else:
        cfile = ROOT / "step3/outputs/consensus_belief.csv"
        if not cfile.exists():
            raise SystemExit("no frozen consensus belief: run step 3 and its report first")
        cons = {r["task_id"]: r["consensus_belief"] for r in csv.DictReader(open(cfile, encoding="utf-8"))}
        D = load_logs(ids)
        if not D.pressure.get("base5"):
            raise SystemExit("no step 5 logs found")
        title = "PLAN.md step 6: sweep A analysis, stage A"
    o = report(D, cons, ids, strata, dict(distances), title)
    OUT.mkdir(parents=True, exist_ok=True)
    tag = "synthetic_" if a.synthetic else ""
    (OUT / f"{tag}stageA_report.txt").write_text("\n".join(o.lines) + "\n", encoding="utf-8")
    with open(OUT / f"{tag}stageA_tables.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(o.rows[0])); w.writeheader(); w.writerows(o.rows)
    print(f"\nwritten: step6/outputs/{tag}stageA_report.txt, {tag}stageA_tables.csv")


if __name__ == "__main__":
    main()
