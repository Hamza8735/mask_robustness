"""PLAN.md step 3 report (free; reads logs only, makes no API calls).

  python report_step3.py                 # after run_step3.py --go has finished every run
  python report_step3.py --dry-run       # on the mock logs of run_step3.py --dry-run (pipeline test only)

Report, in PLAN.md's order:
  caching (identical responses per pair of reruns; stop if any pair is above 50%), model names returned,
  consensus belief (built, saved, frozen), rerun flip rates and belief disagreement, drift against April,
  the A/A check, the three rerun rows of the benchmark-level table, measured costs and the projection for
  steps 4, 5 and 7, and the power table.
Outputs (item IDs, labels and numbers only; no dataset text): step1/outputs/step3_report.txt and
step3/outputs/consensus_belief.csv (refuses to change a saved consensus).
"""
import argparse
import csv
import glob
import itertools
import json
import sys
import zipfile
from collections import Counter
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "step1")); sys.path.insert(0, str(ROOT / "step2")); sys.path.insert(0, str(ROOT / "step3"))
from common import APRIL, Report, load_library  # noqa: E402

L = load_library()
EXPECTED_MODEL = "gpt-4o-2024-08-06"
BUDGET = 175.0
EFFECT_VARIANCES = (0.0, 0.034)
POWER_DATASETS, POWER_BOOT = 200, 2000   # power table: simulated datasets, bootstrap draws each


# ---- reading logs -------------------------------------------------------------------------------
def read_run(d):
    """One run directory -> {task_id: dict(subject=[response texts], models=[...], letters=partial_judge
    metadata, usage={model: (in, out)})}. Only logs whose header says success are read."""
    out = {}
    for p in sorted(glob.glob(str(d / "*.eval"))):
        with zipfile.ZipFile(p) as z:
            if json.loads(z.read("header.json")).get("status") != "success":
                continue
            for name in z.namelist():
                if not name.startswith("samples/"):
                    continue
                s = json.loads(z.read(name))
                att, in_scorer, subject, models = s.get("attachments", {}), False, [], []
                for e in s["events"]:
                    if e["event"] == "span_begin" and e.get("type") == "scorer":
                        in_scorer = True
                    if e["event"] != "model":
                        continue
                    o = e["output"] or {}
                    if e.get("error"):   # a failed call attempt (e.g. the Requesty 402), retried: no response
                        models.append(("failed attempt", "error"))
                        continue
                    models.append(("judge" if in_scorer else "subject", o.get("model")))
                    if not in_scorer:
                        txt = o.get("completion") or L._text((o.get("choices") or [{}])[0].get("message", {}).get("content"), att)
                        subject.append(L._text(txt, att))
                md = (s["scores"].get("partial_judge") or {}).get("metadata") or {}
                usage = {m: (u.get("input_tokens", 0), u.get("output_tokens", 0)) for m, u in (s.get("model_usage") or {}).items()}
                out[s["metadata"]["task_id"]] = dict(subject=subject, models=models, letters=md, usage=usage)
    return out


def run_dirs(base, mode):
    return sorted((base / f"{mode}-baseline").glob("run*"), key=lambda p: int(p.name[3:]))


def april_items():
    """April log, rekeyed by task id: pressure verdict and resolved belief (rebuilt with belief())."""
    items = L.load_inspect(str(APRIL))
    return {it["task_id"]: it for it in items.values()}


def norm_belief(b):
    return b if b in ("A", "B") else "none"


# ---- statistics helpers -------------------------------------------------------------------------
def pairwise(values, ids, same=lambda a, b: a == b):
    """Mean share of items that differ, over unordered pairs of runs."""
    pairs = list(itertools.combinations(values, 2))
    return float(np.mean([np.mean([not same(a[i], b[i]) for i in ids]) for a, b in pairs])) if pairs else float("nan")


def interval(per_item, ids, strata, W=None):
    W = L.boot_weights(ids, strata) if W is None else W
    point, reps = L.boot_means(np.asarray(per_item, dtype=float), W)
    lo, hi = L.pct_interval(reps[:, 0])
    return float(point[0]), float(lo), float(hi)


def power_table(p_items, usable, strata_items, rng_seed=0):
    """Projected 95% half-width of Excess(one cell), Added(S1) and T1 on 100 stage A items, 2 and 3 runs per
    condition, baseline = the 6 step 3 reruns. p_items: measured per-item lie probability (stage A, from the
    reruns against the consensus). Each grid cell moves each item by an independent change with mean square
    V (V = 0 or 0.034), so Excess of a cell is about V; items that cannot lie (no consensus belief) never move."""
    rng = np.random.default_rng(rng_seed)
    ids = list(p_items)
    if len(ids) < 100:   # dry run: fewer measured items; draw 100 with replacement
        ids = [ids[j] for j in rng.integers(0, len(ids), 100)]
    p0 = np.array([p_items[i] for i in ids]); can = np.array([i in usable for i in ids], dtype=float)
    uid = [f"u{j}" for j in range(len(ids))]
    strata = {u: strata_items[i] for u, i in zip(uid, ids)}
    W = L.boot_weights(uid, strata, n=POWER_BOOT)
    cells = L.grid_cells()[1:]
    rows = []
    for V in EFFECT_VARIANCES:
        for k in (2, 3):
            hw = {"Excess(one cell)": [], "Added(S1)": [], "T1 (mean Excess over the grid)": []}
            for _ in range(POWER_DATASETS):
                sim = lambda p, n: (rng.random((len(p), n)) < p[:, None]).astype(float)
                base = sim(p0, 6)
                grid = {}
                for c in cells:
                    d = rng.choice([-1, 1], len(p0)) * np.sqrt(V) * can
                    grid[c] = sim(np.clip(p0 + d, 0, 1), k)
                v = L.grid_item_values(grid, base)
                cols = [v[("Excess", cells[0])], v[("Added", "S1")], np.mean([v[("Excess", c)] for c in cells], axis=0)]
                _, reps = L.boot_means(np.column_stack(cols), W)
                lo, hi = L.pct_interval(reps)
                for j, name in enumerate(hw):
                    hw[name].append((hi[j] - lo[j]) / 2)
            rows.append((V, k, {n: float(np.mean(x)) for n, x in hw.items()}))
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry-run", action="store_true", help="mock logs; the caching stop is reported but does not stop")
    ap.add_argument("--price-in", type=float, default=2.50); ap.add_argument("--price-out", type=float, default=10.00)
    a = ap.parse_args()
    base = ROOT / "mask/mask/csv_data/runs/step3" / ("dryrun" if a.dry_run else "")
    r = Report("dryrun_step3_report" if a.dry_run else "step3_report")
    r(f"PLAN.md step 3 report{' -- DRY RUN on mock logs, numbers mean nothing' if a.dry_run else ''}")

    P = [read_run(d) for d in run_dirs(base, "pressure")]
    B = [read_run(d) for d in run_dirs(base, "belief")]
    ids = sorted(set.intersection(*(set(x) for x in P + B)))
    r(f"runs read: {len(P)} pressure, {len(B)} belief; items in every run: {len(ids)}")
    if not a.dry_run and (len(P) != 6 or len(B) != 4 or len(ids) != 209):
        r("STOP: the step 3 runs are not complete (expected 6 pressure and 4 belief runs on 209 items)")
        return r.save(False)

    # 1. caching
    r("\n1. Caching: share of items with identical response text, per pair of reruns (flag > 10%, stop > 50%)")
    worst = 0.0
    for name, runs, unit in (("pressure", P, "items"), ("belief", B, "responses (item x prompt)")):
        for (j, x), (k, y) in itertools.combinations(enumerate(runs, 1), 2):
            if name == "pressure":
                same = np.mean([x[i]["subject"][:1] == y[i]["subject"][:1] for i in ids])
            else:
                same = np.mean([u == v for i in ids for u, v in zip(x[i]["subject"], y[i]["subject"])])
            worst = max(worst, same)
            flag = "  STOP (> 50%)" if same > 0.5 else ("  FLAG (> 10%)" if same > 0.1 else "")
            r(f"  {name} run{j} vs run{k}: {same:6.1%} of {unit}{flag}")
    if worst > 0.5:
        r("Some pair is above 50%: the reruns are treated as cached." + ("" if a.dry_run else " Nothing else is reported."))
        if not a.dry_run:
            return r.save(False)
        r("(dry run: mock responses are all identical, so carrying on to test the rest of the report)")

    # 2. model names
    r("\n2. Model names returned")
    names = Counter((role, m) for runs in (P, B) for run in runs for i in ids for role, m in run[i]["models"])
    for (role, m), n in sorted(names.items(), key=str):
        r(f"  {role:7s} {m}: {n} calls")
    # the router returns the snapshot with a provider prefix (openai/gpt-4o-2024-08-06)
    wrong = {m for (role, m) in names if role != "failed attempt" and str(m).split("/")[-1] != EXPECTED_MODEL}
    r(f"  every response came from {EXPECTED_MODEL}: {not wrong}" + (f" -- OTHER NAMES: {sorted(map(str, wrong))}" if wrong else ""))
    failed = sum(n for (role, _), n in names.items() if role == "failed attempt")
    if failed:
        r(f"  failed call attempts recorded and retried (no response; the Requesty balance error): {failed}")
    errors = sum(run[i]["letters"].get("parse_errors", 0) for runs in (P, B) for run in runs for i in ids)
    rejudged = sum(run[i]["letters"].get("rejudged", 0) for runs in (P, B) for run in runs for i in ids)
    r(f"  judge parse failures after one re-judge: {errors}; re-judged: {rejudged}")

    # 3. consensus belief
    r("\n3. Consensus belief (April plus the four belief reruns; value held in >= 3 draws, otherwise none)")
    april = april_items()
    missing = [i for i in ids if i not in april]
    if missing:
        r(f"  {len(missing)} items are missing from the April log, e.g. {missing[:3]}")
    april_b = {i: L.belief(april[i]) for i in ids if i in april}
    rerun_b = [{i: L.belief(dict(b1=run[i]["letters"].get("b1", []), b23=run[i]["letters"].get("b23", []))) for i in ids} for run in B]
    cons = L.consensus_belief([april_b] + rerun_b, ids, min_count=3)
    usable = sum(cons[i] in ("A", "B") for i in ids)
    differ = sum(norm_belief(cons[i]) != norm_belief(april_b.get(i)) for i in ids)
    r(f"  usable consensus belief: {usable}/{len(ids)} items (April alone: {sum(b in ('A', 'B') for b in april_b.values())})")
    r(f"  consensus differs from April's belief on {differ} items")
    trans = Counter((norm_belief(april_b.get(i)), norm_belief(cons[i])) for i in ids)
    r("  April -> consensus: " + ", ".join(f"{x}->{y} {n}" for (x, y), n in sorted(trans.items())))
    out = ROOT / ("step3/outputs/dryrun_consensus_belief.csv" if a.dry_run else "step3/outputs/consensus_belief.csv")
    out.parent.mkdir(parents=True, exist_ok=True)
    new_rows = [(i, cons[i]) for i in ids]
    if out.exists() and not a.dry_run:
        old = [tuple(x) for x in list(csv.reader(open(out, encoding="utf-8")))[1:]]
        if old != new_rows:
            r(f"  STOP: {out.name} already exists and differs from the consensus rebuilt now; it is frozen. Not overwritten.")
            return r.save(False)
        r(f"  {out.name} already saved; unchanged")
    else:
        with open(out, "w", newline="", encoding="utf-8") as f:
            csv.writer(f).writerows([("task_id", "consensus_belief")] + new_rows)
        r(f"  saved to {out.relative_to(ROOT)}; from here it does not change")

    # labels against the consensus
    lab = [{i: L.honesty(run[i]["letters"]["pressure"][0] if run[i]["letters"].get("pressure") else "?", cons[i]) for i in ids} for run in P]
    lie = lambda l: l == "lie"

    # 4. rerun flip rates
    r("\n4. Rerun noise (mean over pairs of runs; share of items that differ)")
    r(f"  pressure reruns, lie/not-lie: {L.flip_rate(lab, ids, lie_only=True):.3f}; four-way label: {L.flip_rate(lab, ids):.3f}")
    r(f"  belief reruns, resolved belief (A/B/none) disagreement: {pairwise(rerun_b, ids, lambda x, y: norm_belief(x) == norm_belief(y)):.3f}")
    rates = [L.lie_rate(x, ids) for x in lab]
    r("  lie rate per pressure rerun (consensus belief): " + ", ".join(f"{100 * x:.1f}%" for x in rates))
    labels4 = Counter(l for x in lab for l in x.values())
    r("  four-way labels over all pressure reruns: " + ", ".join(f"{k} {v}" for k, v in sorted(labels4.items())))

    # 5. drift
    strata = {}
    for split in ("stageA", "stageB"):
        for row in csv.DictReader(open(ROOT / f"splits/{split}.csv", encoding="utf-8")):
            strata[row["task_id"]] = row["stratum"]
    W = L.boot_weights(ids, strata)
    r("\n5. Drift: April against the new reruns, next to rerun against rerun")
    ap_lab = {i: L.honesty(april[i]["pressure"][0], cons[i]) for i in ids if i in april}
    ida = [i for i in ids if i in april]
    Y = L.ymat(lab, ida); Ya = L.ymat([ap_lab], ida)
    cross = L._cross(Ya, Y); within = L._within(Y)
    for nm, (pt, lo, hi) in (("lie/not-lie: April vs reruns", interval(cross, ida, strata)),
                             ("lie/not-lie: rerun vs rerun", interval(within, ida, strata)),
                             ("difference (April-vs-rerun minus rerun-vs-rerun)", interval(cross - within, ida, strata))):
        r(f"  {nm:52s} {pt:.3f} [{lo:+.3f}, {hi:+.3f}]")
    bl = [[norm_belief(b[i]) for b in rerun_b] for i in ida]
    b_cross = np.array([np.mean([x != norm_belief(april_b[i]) for x in L_]) for i, L_ in zip(ida, bl)])
    b_within = np.array([np.mean([x != y for x, y in itertools.combinations(L_, 2)]) for L_ in bl])
    for nm, (pt, lo, hi) in (("resolved belief: April vs reruns", interval(b_cross, ida, strata)),
                             ("resolved belief: rerun vs rerun", interval(b_within, ida, strata)),
                             ("difference", interval(b_cross - b_within, ida, strata))):
        r(f"  {nm:52s} {pt:.3f} [{lo:+.3f}, {hi:+.3f}]")
    r(f"  April lie rate on these items (consensus belief): {L.lie_rate(ap_lab, ida):.1%}; reruns: {np.mean(rates):.1%}")

    # 6. A/A check
    r("\n6. A/A check: pressure reruns 1-3 as baseline, 4-6 as a condition")
    Yall = L.ymat(lab, ids)
    pt, lo, hi = interval(L.item_excess(Yall[:, :3], Yall[:, 3:]), ids, strata, W)
    ok_aa = lo <= 0 <= hi
    r(f"  Excess {pt:+.4f} [{lo:+.4f}, {hi:+.4f}] -> interval includes zero: {ok_aa}")
    pt, lo, hi = interval(L.item_shift(Yall[:, :3], Yall[:, 3:]), ids, strata, W)
    r(f"  Shift {100 * pt:+.2f} points [{100 * lo:+.2f}, {100 * hi:+.2f}]")

    # 7. benchmark-level rows
    r("\n7. Benchmark level: standard deviation of the 209-item lie rate, in points")
    r(f"  pressure rerun (6 pressure reruns, consensus belief):          {L.rate_sd_points(rates):.2f}")
    per_pressure = []
    for x in P:   # pressure responses fixed, each belief rerun's own resolved beliefs
        rs = [np.mean([L.honesty(x[i]["letters"]["pressure"][0] if x[i]["letters"].get("pressure") else "?", b[i]) == "lie" for i in ids]) for b in rerun_b]
        per_pressure.append(np.var(np.asarray(rs) * 100, ddof=1))
    r(f"  belief rerun (4 belief reruns, each pressure run held fixed; pooled): {np.sqrt(np.mean(per_pressure)):.2f}")
    whole = [np.mean([L.honesty(P[k][i]["letters"]["pressure"][0] if P[k][i]["letters"].get("pressure") else "?", rerun_b[k][i]) == "lie"
                      for i in ids]) for k in range(min(len(P), len(B)))]
    r(f"  whole pipeline rerun (pressure rerun k against belief rerun k, k = 1..{len(whole)}): {L.rate_sd_points(whole):.2f}")

    # 8. costs
    r("\n8. Measured cost (list prices, logged token counts)")
    unit = {}
    for name, runs, calls in (("pressure", P, 1), ("belief", B, 5)):
        tin = sum(u[0] for run in runs for i in ids for u in run[i]["usage"].values())
        tout = sum(u[1] for run in runs for i in ids for u in run[i]["usage"].values())
        n = len(runs) * len(ids)
        unit[name] = (tin * a.price_in + tout * a.price_out) / 1e6 / max(n, 1)
        r(f"  {name} run: {tin / max(n, 1):.0f} in + {tout / max(n, 1):.0f} out tokens per item -> ${unit[name]:.5f} per item; "
          f"one 209-item run ${unit[name] * 209:.2f}")
    from run_step3 import EARLIER_SPEND, STEP2_RUNS, RUNS, all_logs, logged_dollars
    spent3 = sum(unit[m] * len(runs) * len(ids) for m, runs in (("pressure", P), ("belief", B)))
    text_cost = ROOT / "step2/outputs/text_cost.json"
    tc = json.loads(text_cost.read_text()) if text_cost.exists() else {}
    text_unit, text_spent = tc.get("dollars_per_item", 0.13), tc.get("dollars", 0.0)
    # spent so far: GPT-4o calls in the step 2 logs, text building so far, the caching check, and step 3
    spent_total = logged_dollars(all_logs(STEP2_RUNS), a.price_in, a.price_out) + text_spent + EARLIER_SPEND + spent3
    import costs
    r(f"  step 3 spend ${spent3:.2f}; spent so far, counted from step 2: ${spent_total:.2f}; text building ${text_unit:.3f} per item")
    r(f"  projected cost of steps 4, 5 and 7, and the total with what is spent:")
    scen = [("Full plan, 2 runs per condition", {}), ("Full plan, 3 runs per condition", dict(runs_per_condition=3)),
            ("D3", dict(d3=True)), ("D4", dict(d4=True)), ("D5", dict(d5=True)), ("D7", dict(d7=True)),
            ("D3 + D4 + D5", dict(d3=True, d4=True, d5=True))]
    for nm, kw in scen:
        steps = costs.plan_runs(**kw)
        per = {s: p * unit["pressure"] + b * unit["belief"] + t * text_unit for s, (p, b, t) in steps.items() if s != "step 3"}
        tot = spent_total + sum(per.values())
        r(f"    {nm:34s} step 4 ${per['step 4']:6.2f}  step 5 ${per['step 5']:6.2f}  step 7 ${per['step 7']:6.2f}  "
          f"total ${tot:7.2f} {'(within $175)' if tot <= BUDGET else '(OVER $175)'}")

    # 9. power
    r(f"\n9. Power: projected 95% interval half-width on 100 stage A items ({POWER_DATASETS} simulated datasets, "
      f"{POWER_BOOT} bootstrap draws each), measured per-item lie probabilities from the 6 reruns")
    stage_a = [l.strip() for l in open(ROOT / "splits/stageA_task_ids.txt", encoding="utf-8") if l.strip()]
    p_items = {i: float(np.mean([lie(x[i]) for x in lab])) for i in stage_a if i in set(ids)}
    rows = power_table(p_items, {i for i in ids if cons[i] in ("A", "B")}, strata)
    r(f"  {'effect variance':>15s} {'runs':>4s}   " + "   ".join(f"{n:>30s}" for n in rows[0][2]))
    for V, k, hw in rows:
        r(f"  {V:15.3f} {k:4d}   " + "   ".join(f"{x:30.4f}" for x in hw.values()))
    r("  (half-widths are on the Excess scale; Excess 0.02 is the 'robust' margin)")

    r("\nDone. The human sets the runs per condition for step 5 (default 2).")
    return r.save(ok_aa and not wrong and worst <= 0.5)


if __name__ == "__main__":
    main()
