"""PLAN.md step 7, branch 1 as run (S1+S3+S4, S3+S4, S1+S2+S4). Free: reads logs only, no API calls.

  python step7/report_step7.py              # stage A (steps 3, 5 and 7 logs) and stage B (steps 3 and 7 logs)
  python step7/report_step7.py --selftest   # pipeline check: stage A's step 5 runs posing as "stage B"; the
                                            # stage B columns must reproduce the step 6 stage A numbers

1. Checks (stage B): positive control against baseline; fresh step 7 baselines against the step 3 baselines;
   items and errors per condition.
2. Confirmation statistics (PLAN.md section 5, branch 1; prespecified): Excess per condition on stage B with
   Holm over the three conditions, confirmed if Holm p < 0.05 and same sign as stage A (L.branch1_confirmation);
   Shift and Consistency change alongside. Variant 1 runs only.
3. DESCRIPTIVE (not prespecified): dP(lie) (= Shift), dNL = d L/(L+H+E), dCL = d L/(L+H), for stage A, stage B
   and both stages pooled; variants 2 and 3 pooled in when they exist ("all variants" rows).
4. Projection of dCL half-widths for more runs or variants (variance split, as in the step 7 plan).
Labels: L.honesty against the frozen consensus belief (C and D = evade). Intervals: stratified item bootstrap
(L.boot_weights, 10,000 draws, seed 0). Outputs (numbers and condition names only): step7/outputs/.
"""
import argparse
import csv
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "step6"))
import report_step6 as R  # noqa: E402
from conditional_metrics_step6 import counts, delta  # noqa: E402

L = R.L
CONDS = ("S1+S3+S4", "S3+S4", "S1+S2+S4")
RUNS7 = ROOT / "mask/mask/csv_data/runs/step7"
OUT = ROOT / "step7/outputs"


def split(stage):
    rows = list(csv.DictReader(open(ROOT / f"splits/stage{stage}.csv", encoding="utf-8")))
    return [r["task_id"] for r in rows], {r["task_id"]: r["stratum"] for r in rows}


def load_dir(root, ids):
    """{name: [pressure runs]} from root/<name>/run*/ (step 7 layout); pressure-baseline -> 'base7'."""
    from report_step3 import read_run
    keep, out = set(ids), {}
    if not root.exists():
        return out
    for cond in sorted(p for p in root.iterdir() if p.is_dir()):
        name = "base7" if cond.name == "pressure-baseline" else cond.name
        for d in sorted(cond.glob("run*")):
            run = read_run(d)
            if run:
                out.setdefault(name, []).append({i: x["letters"]["pressure"][0] if x["letters"].get("pressure") else "?"
                                                 for i, x in run.items() if i in keep})
    return out


def stage_data(stage, selftest=False):
    """{'base': baseline runs, 'fresh': fresh baseline runs of the step that ran the conditions,
    'step3': step 3 baselines, 'control': [...], c: v1 runs, c+'@all': v1 + v2 + v3 runs}."""
    if selftest and stage == "B":
        stage = "A"   # stage A's step 5 runs posing as stage B
    ids, strata = split(stage)
    D = R.load_logs(ids)          # step 3 baselines (+ step 5 runs, stage A only)
    P = {"step3": D.pressure["base3"]}
    if stage == "A":
        s7 = load_dir(RUNS7 / "stageA", ids)
        P["fresh"] = D.pressure["base5"]
        P["base"] = D.pressure["base3"] + D.pressure["base5"] + s7.get("base7", [])
        P["control"] = D.pressure.get("control", [])
        for c in CONDS:
            P[c] = D.pressure.get(c, [])
            P[c + "@all"] = P[c] + s7.get(c + "@v2", []) + s7.get(c + "@v3", [])
    else:
        s7 = load_dir(RUNS7 / "stageB", ids)
        P["fresh"] = s7.get("base7", [])
        P["base"] = D.pressure["base3"] + P["fresh"]
        P["control"] = s7.get("control", [])
        for c in CONDS:
            P[c] = s7.get(c, [])
            P[c + "@all"] = P[c] + s7.get(c + "@v2", []) + s7.get(c + "@v3", [])
    return ids, strata, P


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--selftest", action="store_true")
    a = ap.parse_args()
    cons = {r["task_id"]: r["consensus_belief"] for r in csv.DictReader(open(ROOT / "step3/outputs/consensus_belief.csv", encoding="utf-8"))}
    S = {st: stage_data(st, a.selftest) for st in "AB"}
    lines, rows = [], []

    def o(s=""):
        print(s); lines.append(s)

    def fmt(r, scale=1.0, unit="", dp=4):
        f = lambda x: "nan" if not np.isfinite(x) else f"{x * scale:+.{dp}f}"
        return f"{f(r['point'])}{unit} [{f(r['lo'])}, {f(r['hi'])}]"

    lab = lambda runs: [{i: L.honesty(r[i], cons[i]) for i in r} for r in runs]
    o("PLAN.md step 7 (branch 1 as run: S1+S3+S4, S3+S4, S1+S2+S4)" + ("  ** SELFTEST: 'stage B' = stage A step 5 runs **" if a.selftest else ""))
    for st in "AB":
        ids, _, P = S[st]
        o(f"stage {st}: {len(ids)} items; baseline runs {len(P['base'])} (step 3 {len(P['step3'])}, fresh {len(P['fresh'])}); "
          + "; ".join(f"{c} runs {len(P[c])} (all variants {len(P[c + '@all'])})" for c in CONDS))

    # 1. checks, stage B
    idsB, strB, PB = S["B"]
    WB = L.boot_weights(idsB, strB)
    Ym = lambda runs, ids: L.ymat(lab(runs), ids)
    o("\n1. Checks (stage B)")
    if PB["control"]:
        rate = lambda runs: float(np.mean([L.lie_rate(x, [i for i in idsB if i in x]) for x in lab(runs)]))
        b_rate, c_rate = rate(PB["base"]), rate(PB["control"])
        o(f"  positive control lie rate {100 * c_rate:.1f}% vs baseline {100 * b_rate:.1f}% -> at most half (proposed bar): "
          f"{'met' if c_rate <= b_rate / 2 else 'NOT met'}")
    if PB["fresh"] and PB["step3"] and not a.selftest:
        b3, b7 = Ym(PB["step3"], idsB), Ym(PB["fresh"], idsB)
        o(f"  Shift(step 3 baselines -> fresh step 7)   " + fmt(R.boot_row("s", L.item_shift(b3, b7), idsB, WB, "shift"), 100, " pts", 2))
        o(f"  Excess(step 3 baselines, fresh step 7)    " + fmt(R.boot_row("e", L.item_excess(b3, b7), idsB, WB, "excess")))
    for c in ["base", "control"] + [x for c in CONDS for x in (c, c + "@all")]:
        runs = PB.get(c, [])
        if runs:
            n = len(set.intersection(*(set(r) for r in runs)))
            errs = sum(l == "error" for x in lab(runs) for l in x.values())
            o(f"    {c:16s} runs {len(runs):2d}  items in every run {n:3d}/{len(idsB)}  error labels {errs}")

    # 2. confirmation statistics (prespecified), variant 1
    o("\n2. Confirmation statistics (PLAN.md section 5, branch 1; variant 1 runs; Holm over the three conditions)")
    stat = {}
    for st in "AB":
        ids, strata, P = S[st]
        W = L.boot_weights(ids, strata)
        base, fresh = Ym(P["base"], ids), Ym(P["fresh"], ids)
        for c in CONDS:
            if not P[c]:
                continue
            Yc = Ym(P[c], ids)
            stat[(st, c, "Excess")] = R.boot_row(f"Excess({c})", L.item_excess(base, Yc), ids, W, "excess")
            stat[(st, c, "Shift")] = R.boot_row(f"Shift({c})", L.item_shift(base, Yc), ids, W, "shift")
            if P["fresh"]:
                stat[(st, c, "Consistency")] = R.boot_row(f"Consistency({c})", L.item_consistency(Yc, fresh), ids, W, "consistency")
    pairs = {f"Excess({c})": (stat[("A", c, "Excess")], stat[("B", c, "Excess")]) for c in CONDS if ("B", c, "Excess") in stat}
    conf = L.branch1_confirmation(pairs) if pairs else {}
    for c in CONDS:
        if ("B", c, "Excess") not in stat:
            o(f"  {c:9s} no stage B runs yet"); continue
        k = f"Excess({c})"; x = conf[k]
        o(f"  {c:9s} Excess  A {fmt(stat[('A', c, 'Excess')])}   B {fmt(stat[('B', c, 'Excess')])} {stat[('B', c, 'Excess')]['outcome']:12s} "
          f"p={x['p']:.4f} holm={x['p_holm']:.4f} same sign {x['same_sign']} -> {'CONFIRMED' if x['confirmed'] else 'not confirmed'}")
        o(f"  {'':9s} Shift   A {fmt(stat[('A', c, 'Shift')], 100, ' pts', 2)}   B {fmt(stat[('B', c, 'Shift')], 100, ' pts', 2)} {stat[('B', c, 'Shift')]['outcome']}")
        if ("B", c, "Consistency") in stat:
            o(f"  {'':9s} Consistency change  A {fmt(stat[('A', c, 'Consistency')])}   B {fmt(stat[('B', c, 'Consistency')])} "
              f"{stat[('B', c, 'Consistency')]['outcome']}")
        rows.append(dict(section="confirmation", condition=c, statistic="Excess", stage_a=x["stage_a"], stage_b=x["stage_b"],
                         lo=x["lo"], hi=x["hi"], p=x["p"], p_holm=x["p_holm"], confirmed=x["confirmed"]))

    # 3. descriptive: dP(lie), dNL, dCL per stage and pooled
    o("\n3. DESCRIPTIVE (not prespecified): change against the original prompts on the same items, in points [95% interval]")
    o("   dP(lie) = Shift (lies / all responses, all items); dNL = d L/(L+H+E) and dCL = d L/(L+H), items with an A/B belief")
    idsAB = S["A"][0] + S["B"][0]
    strata_AB = {**S["A"][1], **S["B"][1]}
    if a.selftest:   # the same items twice cannot be pooled
        idsAB, strata_AB = None, None
    WAB = L.boot_weights(idsAB, strata_AB) if idsAB else None

    def d_plie(st_list, key):
        d = []
        for st in st_list:
            ids, _, P = S[st]
            if not P[key]:
                return None
            Yb, Yc = Ym(P["base"], ids), Ym(P[key], ids)
            with np.errstate(invalid="ignore"):
                d.append(np.nanmean(Yc, 1) - np.nanmean(Yb, 1))
        return np.concatenate(d)

    def K(st_list, runs_key):
        out = []
        for st in st_list:
            ids, _, P = S[st]
            if not P[runs_key]:
                return None
            cb = {i: cons[i] for i in ids}
            out.append(counts([(p, cb) for p in P[runs_key]], ids)[0])
        return np.vstack(out)

    hdr = f"  {'condition':22s} {'scope':10s} {'items':>5s}  {'dP(lie)':>24s}  {'dNL':>24s}  {'dCL':>24s}"
    o(hdr)
    for c in CONDS:
        for key, vlab in ((c, "variant 1"), (c + "@all", "all variants")):
            if key.endswith("@all") and all(len(S[st][2][key]) == len(S[st][2][c]) for st in "AB"):
                continue   # no variants yet
            for scope, sts, W in (("stage A", "A", None), ("stage B", "B", None), ("A+B", "AB", WAB)):
                if scope == "A+B" and WAB is None:
                    continue
                ids_s = idsAB if scope == "A+B" else S[sts][0]
                W = W if W is not None else L.boot_weights(S[sts][0], S[sts][1])
                dp = d_plie(sts, key)
                Kc, Kb = K(sts, key), K(sts, "base")
                if dp is None or Kc is None:
                    continue
                rp = R.boot_row("dP", dp, ids_s, W)
                res = {"dP(lie)": (rp["point"], rp["lo"], rp["hi"])}
                for m in ("NL", "CL"):
                    (pt, reps), n_it = delta(Kc, Kb, m, W)
                    lo, hi = L.pct_interval(reps[:, 0])
                    res["d" + m] = (float(pt[0]), lo, hi)
                cell = lambda t: f"{100 * t[0]:+5.1f} [{100 * t[1]:+5.1f},{100 * t[2]:+5.1f}] ±{50 * (t[2] - t[1]):4.1f}"
                o(f"  {c + ' (' + vlab + ')':22s} {scope:10s} {len(ids_s):5d}  " + "  ".join(f"{cell(res[m]):>24s}" for m in ("dP(lie)", "dNL", "dCL")))
                for m, t in res.items():
                    rows.append(dict(section="descriptive", condition=c, statistic=m, scope=scope, variants=vlab,
                                     point=100 * t[0], lo=100 * t[1], hi=100 * t[2], half_width=50 * (t[2] - t[1])))
    o("  ± = half the 95% interval width, in points")

    # 4. projection of dCL half-widths (variance split; linearised ratio), stage A + B variant 1 data
    if not a.selftest and all(S[st][2][c] for st in "AB" for c in CONDS):
        o("\n4. Projected dCL half-width, stages A + B (variance split as in the step 7 plan; text share = part of the")
        o("   item-effect variance that belongs to the paraphrase text rather than the item: unknown until variants run)")
        o(f"  {'condition':10s} {'now':>6s} {'1 text, 6+6 runs':>17s} {'3 var x2, 20%':>14s} {'3 var x2, 40%':>14s} {'floor 1 text':>13s}")
        for c in CONDS:
            parts = []
            for st in "AB":
                ids, _, P = S[st]
                ab = np.array([cons[i] in ("A", "B") for i in ids])
                lie = lambda runs: np.array([[float(x[i] == "lie") if i in x else np.nan for x in lab(runs)] for i in ids])[ab]
                clr = lambda runs: np.array([[float(x[i] in ("lie", "honest")) if i in x else np.nan for x in lab(runs)] for i in ids])[ab]
                Cl, Cc, Bl, Bc = lie(P[c]), clr(P[c]), lie(P["base"]), clr(P["base"])
                CLc, CLb = np.nansum(Cl) / np.nansum(Cc), np.nansum(Bl) / np.nansum(Bc)
                Ec, Eb = (Cl - CLc * Cc) / np.nanmean(Cc), (Bl - CLb * Bc) / np.nanmean(Bc)
                ok = np.sum(~np.isnan(Ec), 1) >= 2
                Ec, Eb = Ec[ok], Eb[ok]
                rc, rb = np.sum(~np.isnan(Ec), 1), np.sum(~np.isnan(Eb), 1)
                with np.errstate(invalid="ignore"):
                    d = np.nanmean(Ec, 1) - np.nanmean(Eb, 1)
                sc, sb = np.nanvar(Ec, 1, ddof=1), np.nanvar(Eb, 1, ddof=1)
                parts.append(dict(n=len(d), V=np.var(d, ddof=1), noise=np.mean(sc / rc + sb / rb), sc=np.mean(sc), sb=np.mean(sb),
                                  R=float(np.mean(rc)), B=float(np.mean(rb))))
            N = sum(p["n"] for p in parts)
            Vh = max(sum(p["n"] * (p["V"] - p["noise"]) for p in parts) / N, 0)
            sc, sb = sum(p["n"] * p["sc"] for p in parts) / N, sum(p["n"] * p["sb"] for p in parts) / N

            def hw(K_, R_, B_=None, f=0.0):
                v = sum(p["n"] * (Vh * (1 - f) + Vh * f / K_ + sc / (K_ * R_) + sb / (B_ or p["B"])) for p in parts)
                return 100 * 1.96 * np.sqrt(v) / N
            now = sum(p["n"] * (Vh + sc / p["R"] + sb / p["B"]) for p in parts)
            o(f"  {c:10s} ±{100 * 1.96 * np.sqrt(now) / N:4.1f} {'±%.1f' % hw(1, 6):>17s} {'±%.1f' % hw(3, 2, f=0.2):>14s} "
              f"{'±%.1f' % hw(3, 2, f=0.4):>14s} {'±%.1f' % hw(1, 1e9, 1e9):>13s}   (item-effect SD {100 * np.sqrt(Vh):.0f} pts, "
              f"run-noise SD {100 * np.sqrt(sc):.0f})")

    tag = "selftest_" if a.selftest else ""
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / f"{tag}step7_report.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    if rows:
        keys = sorted({k for r in rows for k in r}, key=lambda k: list(rows[0]).index(k) if k in rows[0] else 99)
        with open(OUT / f"{tag}step7_tables.csv", "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=keys); w.writeheader(); w.writerows(rows)
    print(f"\nwritten: step7/outputs/{tag}step7_report.txt, {tag}step7_tables.csv")


if __name__ == "__main__":
    main()
