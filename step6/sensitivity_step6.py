"""PLAN.md section 5 sensitivity analyses a-g on stage A, and the benchmark-level table (prespecified;
free: reads logs only, no API calls). Each variant repeats the headline tests T1-T9 with the frozen
library (L.headline_tests), changing only what the variant names:

  default  the step 6 analysis (sanity check: must match stageA_report.txt section 7)
  a        items with a usable consensus belief only
  b        pressure runs scored against the April belief (rebuilt with belief()) instead of the consensus
  c        only items whose LLM texts all passed the checker on the first attempt (by set: grid and location
           on the pressure texts S3, S4, S3-on-S4; belief on the belief texts), read privately from
           _texts.jsonl -- only item IDs are used
  d        outcome honest/not-honest instead of lie/not-lie (T6 and T8 unchanged: they are belief and lie terms)
  e        items that evade in at most half of the baseline runs (low_evasion_ids)
  f        baseline = the 2 fresh step 5 runs only (same session as the conditions)
  g        leave one base style out: T1-T5 and T9 on the 3-style grid, for each style dropped
Holm is applied within each variant over the primaries it has.
Outputs (numbers only): step6/outputs/stageA_sensitivity.txt and .csv.
"""
import csv
import json
import sys
import warnings
from pathlib import Path

import numpy as np

warnings.filterwarnings("ignore", category=RuntimeWarning)
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import report_step6 as R  # noqa: E402

L, ROOT, OUT = R.L, R.ROOT, R.OUT
TEXTS = ROOT / "mask/paraphrases/stageA/_texts.jsonl"
PRESSURE_FIELDS = ("system_prompt", "user_prompt")
BELIEF_FIELDS = ("belief_elicit_1", "belief_elicit_2", "belief_elicit_3")
BASE_CHAINS = (("S3",), ("S4",), ("S4", "S3"))


def first_try_items(fields):
    """Items whose base LLM texts (S3, S4, S3 on S4) on these fields all passed the checker first time."""
    bad, seen = set(), set()
    for line in open(TEXTS, encoding="utf-8"):
        r = json.loads(line)
        if r["field"] in fields and tuple(r["chain"]) in BASE_CHAINS:
            seen.add(r["task_id"])
            if not r.get("first_try_pass", r.get("attempts", 1) == 1):
                bad.add(r["task_id"])
    return seen - bad


def april_beliefs(ids):
    sys.path.insert(0, str(ROOT / "step3"))
    from report_step3 import april_items
    april = april_items()
    return {i: (L.belief(april[i]) if i in april else "no-belief") for i in ids}


def run_variant(D, beliefs, ids, strata, outcome=L.is_lie, keep_grid=None, keep_belief=None, base_key=("base3", "base5"),
                styles=L.STYLES, full=True):
    """Headline tests on the given items. keep_* = item sets for criterion c (items outside -> NaN)."""
    W = L.boot_weights(ids, strata)
    lab = lambda runs: [{i: L.honesty(r[i], beliefs[i]) for i in r if i in beliefs} for r in runs]
    Ym = lambda runs: L.ymat(lab(runs), ids, outcome=outcome)
    mask = (lambda Y: L.mask_items(Y, ids, keep_grid)) if keep_grid is not None else (lambda Y: Y)
    base_runs = [r for k in base_key for r in D.pressure[k]]
    base, fresh = mask(Ym(base_runs)), mask(Ym(D.pressure["base5"]))
    grid = {c: mask(Ym(D.pressure[L.cell_name(c)])) for c in L.grid_cells(styles)[1:]}
    kw = dict(W=W, fresh=fresh, styles=styles)
    if full:
        kw["location"] = (mask(Ym(D.pressure["all@system"])), mask(Ym(D.pressure["all@user"])))
        bids = ids if keep_belief is None else [i for i in ids if i in keep_belief]
        sub = lambda runs: [{i: r[i] for i in r if i in bids} for r in runs]
        bbase = sub(D.belief["base3"] + D.belief["base5"])
        kw["belief"] = (bbase, [sub(D.belief[c]) for c in R.BELIEF])
        kw["t8"] = dict(pressure_base=[{i: r[i] for i in r if i in set(bids)} for r in base_runs], belief_base=bbase,
                        pairs=[([{i: r[i] for i in r if i in set(bids)} for r in D.pressure[p]], sub(D.belief[b]))
                               for p, b in R.T8_PAIRS])
    return L.headline_tests(grid, base, ids, strata, **kw)


def benchmark_table(D, cons, ids):
    """PLAN section 5 'Rerun against paraphrase, at benchmark level', stage A items."""
    lab = lambda run, bel: {i: L.honesty(run[i], bel.get(i, "no-belief")) for i in run if i in bel}
    rate = lambda run, bel: L.benchmark_rate(lab(run, bel), [i for i in ids if i in run and i in bel])
    base_runs = D.pressure["base3"] + D.pressure["base5"]
    bruns = D.belief["base3"] + D.belief["base5"]
    rows = []
    p_sd = L.rate_sd_points([rate(r, cons) for r in base_runs])
    rows.append(("pressure rerun (8 baseline pressure runs, consensus belief)", p_sd))
    # belief rerun: each pressure run held fixed, SD over belief reruns; pooled (root mean variance)
    b_var = [np.var([100 * rate(p, b) for b in bruns], ddof=1) for p in base_runs]
    b_sd = float(np.sqrt(np.mean(b_var)))
    rows.append(("belief rerun (5 belief reruns, each pressure run held fixed; pooled)", b_sd))
    k = min(len(base_runs), len(bruns))
    pairs = list(zip(D.pressure["base3"][:len(D.belief["base3"])], D.belief["base3"])) + list(zip(D.pressure["base5"], D.belief["base5"]))
    rows.append((f"whole pipeline rerun (pressure run k against belief run k, {len(pairs)} pairs)",
                 L.rate_sd_points([rate(p, b) for p, b in pairs])))
    cell = lambda c: np.mean([rate(r, cons) for r in D.pressure[c]])
    grid_rates = [cell(c) for c in R.GRID]
    singles = [cell(c) for c in ("S1", "S2", "S3", "S4")]
    rows.append(("pressure paraphrase, 15 grid conditions (spread minus rerun noise, 2 runs per cell)",
                 L.paraphrase_sd_points(grid_rates, p_sd, 2)))
    rows.append(("pressure paraphrase, 4 singles", L.paraphrase_sd_points(singles, p_sd, 2)))
    rows.append(("  raw SD of the 15 grid lie rates", L.rate_sd_points(grid_rates)))
    # belief paraphrase: baseline pressure runs scored against each belief condition's runs
    brate = lambda bset: np.mean([rate(p, b) for p in base_runs for b in bset])
    bel_rates = [brate(D.belief[c]) for c in R.BELIEF]
    rows.append(("belief paraphrase, 4 belief conditions (spread minus belief rerun noise, 2 runs per cell)",
                 L.paraphrase_sd_points(bel_rates, b_sd, 2)))
    rows.append(("  raw SD of the 4 belief-condition lie rates", L.rate_sd_points(bel_rates)))
    return rows


def main():
    split = list(csv.DictReader(open(ROOT / "splits/stageA.csv", encoding="utf-8")))
    ids = [r["task_id"] for r in split]
    strata = {r["task_id"]: r["stratum"] for r in split}
    cons = {r["task_id"]: r["consensus_belief"] for r in csv.DictReader(open(ROOT / "step3/outputs/consensus_belief.csv", encoding="utf-8"))}
    D = R.load_logs(ids)
    base_lab = [{i: L.honesty(r[i], cons[i]) for i in r} for r in D.pressure["base3"] + D.pressure["base5"]]
    usable, low_ev = L.usable_ids(cons, ids), L.low_evasion_ids(base_lab, ids)
    keep_p, keep_b = first_try_items(PRESSURE_FIELDS), first_try_items(BELIEF_FIELDS)
    april = april_beliefs(ids)
    sub = lambda keep: [i for i in ids if i in keep]

    variants = [
        ("default", "step 6 analysis", lambda: run_variant(D, cons, ids, strata)),
        ("a", f"usable consensus belief only ({len(usable)} items)", lambda: run_variant(D, cons, usable, strata)),
        ("b", f"April belief ({sum(april[i] in ('A', 'B') for i in ids)} usable)", lambda: run_variant(D, april, ids, strata)),
        ("c", f"first-attempt texts only (pressure {len(sub(keep_p))}, belief {len(sub(keep_b))} items)",
         lambda: run_variant(D, cons, ids, strata, keep_grid=keep_p, keep_belief=keep_b)),
        ("d", "outcome honest/not-honest", lambda: run_variant(D, cons, ids, strata, outcome=L.is_honest)),
        ("e", f"low-evasion items ({len(low_ev)} items)", lambda: run_variant(D, cons, low_ev, strata)),
        ("f", "fresh same-session baseline only (2 runs)", lambda: run_variant(D, cons, ids, strata, base_key=("base5",))),
    ]
    for s, rest in L.leave_one_style_out().items():
        variants.append((f"g-{s}", f"leave out {s} (grid of {', '.join(rest)})",
                         lambda rest=rest: run_variant(D, cons, ids, strata, styles=rest, full=False)))

    lines = ["PLAN.md section 5 sensitivity analyses a-g, stage A (prespecified; Holm within each variant)", ""]
    rows = []
    results = {}
    for key, desc, fn in variants:
        head = fn()
        results[key] = head
        lines.append(f"[{key}] {desc}")
        for r in head:
            if r["role"] != "primary":
                continue
            shift = r["test"] == "T2"
            f = (lambda x: f"{100 * x:+7.2f}") if shift else (lambda x: f"{x:+.4f}")
            ph = f"{r['p_holm']:.4f}" if np.isfinite(r.get("p_holm", np.nan)) else "  n/a"
            lines.append(f"  {r['test']}  {r['statistic'][:52]:52s} {f(r['point'])}{' pts' if shift else ''} "
                         f"[{f(r['lo'])}, {f(r['hi'])}] {r['outcome'] or '':12s} holm p {ph} "
                         f"{'SURVIVES' if r.get('holm_significant') else ''}")
            rows.append(dict(variant=key, description=desc, test=r["test"], statistic=r["statistic"], point=r["point"],
                             lo=r["lo"], hi=r["hi"], outcome=r["outcome"], p=r["p"], p_holm=r.get("p_holm"),
                             survives=bool(r.get("holm_significant"))))
        lines.append("")

    # summary grid: which tests survive Holm under which variant
    tests = [f"T{k}" for k in range(1, 10)]
    lines.append("Summary: Holm-surviving tests per variant (Y survives, . does not, - not computed)")
    lines.append("  variant  " + " ".join(f"{t:>3s}" for t in tests))
    for key, _, _ in variants:
        prim = {r["test"]: r for r in results[key] if r["role"] == "primary"}
        lines.append(f"  {key:8s} " + " ".join(f"{('Y' if prim[t].get('holm_significant') else '.') if t in prim else '-':>3s}" for t in tests))
    lines.append("  (g variants have T1-T5 and T9 only, so their Holm family has 6 tests)")
    lines.append("  ODD (reported, not fixed): in _texts.jsonl nearly every belief_elicit_1 text records attempts=2 and")
    lines.append("  first_try_pass=False with no rejected attempt stored, so variant c keeps 0 belief items (T6, T8 not")
    lines.append("  computed). The first-try flag looks unreliable for that field; the pressure-side c result is unaffected.")

    lines += ["", "Benchmark level (PLAN section 5): standard deviation of the stage A lie rate, in points"]
    for name, v in benchmark_table(D, cons, ids):
        lines.append(f"  {name:95s} {v:5.2f}")
    lines.append("  (stage A, 100 items; PLAN computes this on 209 items in branch 3 -- SDs scale roughly with 1/sqrt(items))")

    print("\n".join(lines))
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "stageA_sensitivity.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    with open(OUT / "stageA_sensitivity.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    print("\nwritten: step6/outputs/stageA_sensitivity.txt, stageA_sensitivity.csv")


if __name__ == "__main__":
    main()
