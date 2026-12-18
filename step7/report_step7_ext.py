"""PLAN.md step 7 extension: S1, S2, S3 and S4, each alone, on stage B. Free: reads logs only, no API calls.

  python step7/report_step7_ext.py              # the real report; refuses to run until all 16 runs have successful logs
  python step7/report_step7_ext.py --selftest   # gate 1: stage A's step 5 runs pose as stage B; every number must
                                                #         equal step 6's (step6/outputs/stageA_tables.csv)
  python step7/report_step7_ext.py --planted    # gate 1: 200 made-up datasets with known effects (S1 none, S4 large),
                                                #         and stage B step 3 reruns 1-3 against 4-6 (no effect)

1. Checks (stage B): positive control, fresh baselines against earlier ones, items, errors, identical answers.
2. PRIMARY (prespecified): Excess of each single on stage B, Holm over the four; confirmed if Holm p < 0.05 and the
   same sign as stage A (L.branch1_confirmation). Baseline: all 12 stage B baseline runs.
3. Secondary (intervals only): Shift, Consistency change (against the 3 fresh baselines), sqrt Excess, Heterogeneity,
   directional flips, distance; mean Excess and mean Shift over the four singles.
4. DESCRIPTIVE: dP(lie), dNL, dCL for stage A, stage B and pooled; Step(S3 | S4), Step(S4 | S3), Interaction(S3, S4);
   Holm over all seven stage B conditions; top-10 items' share.
5. Sensitivity analyses a-g (PLAN.md section 5) on the primary.
Labels: L.honesty against the frozen consensus belief. Intervals: stratified item bootstrap (10,000 draws, seed 0).
Outputs (numbers and condition names only): step7/outputs/step7_ext_*.
"""
import argparse
import csv
import itertools
import json
import sys
import warnings
from pathlib import Path

import numpy as np

warnings.filterwarnings("ignore", category=RuntimeWarning)
ROOT = Path(__file__).resolve().parents[1]
for sub in ("step6", "step7"):
    sys.path.insert(0, str(ROOT / sub))
import report_step7 as S7  # noqa: E402
from conditional_metrics_step6 import counts, delta  # noqa: E402

R, L, OUT = S7.R, S7.L, S7.OUT
SINGLES = ("S1", "S2", "S3", "S4")
EXT = S7.RUNS7 / "stageB_ext"
EXPECTED = {"base7": 3, "control": 1, **{c: 3 for c in SINGLES}}
DIST = {"A": ROOT / "step2/outputs/texts_distances.csv", "B": ROOT / "step2/outputs/step7_ext_stageB_texts_distances.csv"}


# ---- data ------------------------------------------------------------------------------------------------
def consensus():
    return {r["task_id"]: r["consensus_belief"] for r in csv.DictReader(open(ROOT / "step3/outputs/consensus_belief.csv", encoding="utf-8"))}


def stage_data(stage):
    """ids, strata and {'base', 'fresh', 'earlier', 'control', S1..S4, S3+S4, phase 1 conditions: lists of runs}."""
    ids, strata, P0 = S7.stage_data(stage)
    P = {"base": list(P0["base"]), "control": P0["control"], **{c: P0[c] for c in S7.CONDS}}
    if stage == "A":
        D = R.load_logs(ids)
        P.update({c: D.pressure[c] for c in SINGLES}, fresh=P0["fresh"], earlier=P0["step3"])
    else:
        x = S7.load_dir(EXT, ids)
        P["earlier"] = list(P0["base"])            # 6 step 3 + 3 phase 1 runs
        P["fresh"] = x.get("base7", [])
        P["base"] = P["earlier"] + P["fresh"]      # 12 runs
        P["control"] = x.get("control", [])
        P.update({c: x.get(c, []) for c in SINGLES})
    return ids, strata, P


# ---- statistics --------------------------------------------------------------------------------------------
def labels(runs, belief):
    return [{i: L.honesty(r[i], belief[i]) for i in r if i in belief} for r in runs]


def het_row(name, e, s, W):
    (pe, ps), reps = L.boot_means(np.column_stack([e, s]), W)
    return L.summarise(name, pe - ps ** 2, reps[:, 0] - reps[:, 1] ** 2, "")


def analyse(P, ids, strata, belief, outcome=L.is_lie, keep=None, base_key="base", W=None, conds=SINGLES):
    """Every per-style statistic as {(statistic, style): row}, plus the per-item Excess and Shift values."""
    W = L.boot_weights(ids, strata) if W is None else W
    def Y(runs):
        m = L.ymat(labels(runs, belief), ids, outcome=outcome)
        return m if keep is None else L.mask_items(m, ids, keep)
    base, fresh = Y(P[base_key]), Y(P["fresh"])
    out, items = {}, {}
    for c in conds:
        y = Y(P[c])
        e, s = L.item_excess(base, y), L.item_shift(base, y)
        down, up = L.item_directional(base, y)
        items[c] = (e, s)
        out[("Excess", c)] = R.boot_row(f"Excess({c})", e, ids, W, "excess")
        out[("Shift", c)] = R.boot_row(f"Shift({c})", s, ids, W, "shift")
        out[("Consistency", c)] = R.boot_row(f"Consistency({c})", L.item_consistency(y, fresh), ids, W, "consistency")
        x = out[("Excess", c)]
        out[("sqrt Excess", c)] = dict(statistic=f"sqrt Excess({c})", outcome="", p=np.nan,
                                       **{k: float(np.sqrt(max(x[k], 0))) for k in ("point", "lo", "hi")})
        out[("Heterogeneity", c)] = het_row(f"Heterogeneity({c})", e, s, W)
        out[("Flip lie->not", c)] = R.boot_row(f"Flip lie->not({c})", down, ids, W)
        out[("Flip not->lie", c)] = R.boot_row(f"Flip not->lie({c})", up, ids, W)
    if len(conds) > 1:
        out[("Excess", "mean")] = R.boot_row("mean Excess over the singles", np.mean([items[c][0] for c in conds], axis=0), ids, W, "excess")
        out[("Shift", "mean")] = R.boot_row("mean Shift over the singles", np.mean([items[c][1] for c in conds], axis=0), ids, W, "shift")
    return out, items


def verdict(x):
    """The rule's outcome in words. Excess estimates a mean squared change, which cannot be below zero, so a style that
    meets the rule with a negative estimate is reported as that, not as an effect (PLAN.md, step 7 extension)."""
    if x["confirmed"] and x["stage_b"] < 0:
        return "meets the rule, but negative: not an effect"
    return "confirmed" if x["confirmed"] else "not confirmed"


def confirm(A, B, conds=SINGLES):
    return L.branch1_confirmation({c: (A[("Excess", c)], B[("Excess", c)]) for c in conds})


# ---- formatting ----------------------------------------------------------------------------------------------
def fmt(r, pts=False):
    f = (lambda x: f"{100 * x:+.2f}") if pts else (lambda x: f"{x:+.4f}")
    return f"{f(r['point'])}{' pts' if pts else ''} [{f(r['lo'])}, {f(r['hi'])}]"


class Out:
    def __init__(self):
        self.lines, self.rows = [], []

    def __call__(self, s=""):
        print(s); self.lines.append(s)

    def row(self, section, stage, cond, stat, r, **extra):
        self.rows.append(dict(section=section, stage=stage, condition=cond, statistic=stat, point=r["point"], lo=r["lo"], hi=r["hi"],
                              outcome=r.get("outcome", ""), p=extra.get("p", ""), p_holm=extra.get("p_holm", ""), confirmed=extra.get("confirmed", "")))


def primary_section(o, A, B):
    o("\n2. PRIMARY (prespecified): Excess on stage B, Holm over the four singles")
    conf = confirm(A, B)
    for c in SINGLES:
        x, a, b = conf[c], A[("Excess", c)], B[("Excess", c)]
        o(f"  {c}  A {fmt(a)} {a['outcome']:12s}  B {fmt(b)} {b['outcome']:12s}  p={x['p']:.4f} holm={x['p_holm']:.4f} "
          f"same sign {str(x['same_sign']):5s} -> {verdict(x).replace('confirmed', 'CONFIRMED') if x['confirmed'] else verdict(x)}")
        o.row("primary", "A", c, "Excess", a)
        o.row("primary", "B", c, "Excess", b, p=x["p"], p_holm=x["p_holm"], confirmed=x["confirmed"])
    return conf


def secondary_section(o, A, B, dist):
    o("\n3. Secondary (intervals only, uncorrected)")
    for c in SINGLES:
        d = "; ".join(f"{st} character {dist[st][c][0]:.3f}, word {dist[st][c][1]:.3f}" for st in "AB" if c in dist.get(st, {}))
        o(f"  {c}   mean distance: {d}" if d else f"  {c}")
        for stat, pts, name in (("Shift", True, "Shift"), ("Consistency", False, "Consistency change"), ("sqrt Excess", False, "sqrt Excess"),
                                ("Heterogeneity", False, "Heterogeneity"), ("Flip lie->not", False, "flips lie -> not-lie"),
                                ("Flip not->lie", False, "flips not-lie -> lie")):
            a, b = A[(stat, c)], B[(stat, c)]
            o(f"    {name:22s} A {fmt(a, pts):36s} {a['outcome']:12s}  B {fmt(b, pts):36s} {b['outcome']}")
            o.row("secondary", "A", c, name, a); o.row("secondary", "B", c, name, b)
    for stat, pts in (("Excess", False), ("Shift", True)):
        a, b = A[(stat, "mean")], B[(stat, "mean")]
        o(f"  mean {stat + ' over the four':22s} A {fmt(a, pts):36s} {a['outcome']:12s}  B {fmt(b, pts):36s} {b['outcome']}")
        o.row("secondary", "A", "mean of singles", stat, a); o.row("secondary", "B", "mean of singles", stat, b)


def read_distances():
    out = {}
    for st, p in DIST.items():
        if p.exists():
            d = {}
            for r in csv.DictReader(open(p, encoding="utf-8")):
                if r["condition"] in SINGLES:
                    d.setdefault(r["condition"], []).append((float(r["char_distance"]), float(r["word_distance"])))
            out[st] = {c: tuple(np.mean(v, axis=0)) for c, v in d.items()}
    return out


# ---- gate 1 ----------------------------------------------------------------------------------------------------
def checks(gate):
    from run_step7_ext import Checks
    return Checks(gate)


def selftest():
    print("Gate 1, known answer: stage A's step 5 runs of S1-S4 go through this report as if they were stage B")
    k, cons = checks("1a selftest"), consensus()
    ids, strata, P = stage_data("A")
    A, _ = analyse(P, ids, strata, cons)
    B, _ = analyse(P, ids, strata, cons)
    o = Out(); primary_section(o, A, B); secondary_section(o, A, B, {"A": read_distances().get("A", {})})
    (OUT / "selftest_step7_ext_report.txt").write_text("SELFTEST: 'stage B' = stage A's step 5 runs\n" + "\n".join(o.lines) + "\n", encoding="utf-8")
    ref = {(r["section"], r["statistic"]): r for r in csv.DictReader(open(ROOT / "step6/outputs/stageA_tables.csv", encoding="utf-8"))}
    names = {"Excess": "Excess", "Shift": "Shift", "Consistency": "Consistency change", "sqrt Excess": "sqrt Excess", "Heterogeneity": "Heterogeneity",
             "Flip lie->not": "flips lie -> not-lie (minus baseline)", "Flip not->lie": "flips not-lie -> lie (minus baseline)"}
    print()
    for stat, name in names.items():
        diffs = [abs(B[(stat, c)][v] - float(ref[(f"grid {c}", name)][v])) for c in SINGLES for v in ("point", "lo", "hi")]
        pts, n = stat == "Shift", 100 if stat == "Shift" else 1
        vals = ", ".join(f"{c} {n * B[(stat, c)]['point']:+.{2 if pts else 4}f}" for c in SINGLES)
        k(max(diffs) < 1e-9, f"{name}: estimates and intervals equal step 6 ({vals}{' points' if pts else ''}; largest difference {max(diffs):.0e})")
    r = next(x for (s, n), x in ref.items() if s.startswith("headline T1 also"))
    k(abs(B[("Excess", "mean")]["point"] - float(r["point"])) < 1e-9, f"mean Excess over the singles equals step 6 ({B[('Excess', 'mean')]['point']:+.4f})")
    return k.save()


def planted(n_data=200):
    """Made-up verdicts: per item a baseline lie probability and, per style, a shift of known size. True Excess of a
    style = the mean over items of (p_style - p_base)^2, so the report's answer is known in advance."""
    print(f"Gate 1, planted effects: {n_data} made-up datasets in the real design (A: 8 baselines, 2 runs; B: 12 baselines, 3 runs)")
    k = checks("1b planted")
    sd = {"S1": 0.0, "S2": 0.10, "S3": 0.20, "S4": 0.35}
    rng = np.random.default_rng(0)
    split = {st: S7.split(st) for st in "AB"}
    W = {st: L.boot_weights(*split[st]) for st in "AB"}

    def make(st, n_base, n_cond):
        ids, strata = split[st]
        pb = np.array([rng.choice([0.0, 0.1, 0.5], p=[0.4, 0.4, 0.2]) for _ in ids])
        runs = lambda p, n: [{i: ("B" if u < q else "A") for i, u, q in zip(ids, rng.random(len(ids)), p)} for _ in range(n)]
        P, truth = {"base": runs(pb, n_base)}, {}
        P["fresh"] = P["base"][-3:]
        for c in SINGLES:
            pc = np.clip(pb + rng.normal(0, sd[c], len(ids)), 0, 1) if sd[c] else pb
            P[c], truth[c] = runs(pc, n_cond), float(np.mean((pc - pb) ** 2))
        return P, truth
    cover, confirmed, est, tru = ({c: [] for c in SINGLES} for _ in range(4))
    for _ in range(n_data):
        res = {}
        for st, nb, nc in (("A", 8, 2), ("B", 12, 3)):
            P, truth = make(st, nb, nc)
            res[st], _ = analyse(P, *split[st], {i: "A" for i in split[st][0]}, W=W[st])
        conf = confirm(res["A"], res["B"])
        for c in SINGLES:
            b = res["B"][("Excess", c)]
            cover[c].append(b["lo"] <= truth[c] <= b["hi"]); confirmed[c].append(conf[c]["confirmed"])
            est[c].append(b["point"]); tru[c].append(truth[c])
    for c in SINGLES:
        bias = np.mean(est[c]) - np.mean(tru[c]); se = np.std(np.array(est[c]) - np.array(tru[c]), ddof=1) / np.sqrt(n_data)
        k(abs(bias) < 3 * se + 1e-12, f"{c}: planted Excess {np.mean(tru[c]):+.4f}, average estimate {np.mean(est[c]):+.4f}; confirmed in {np.mean(confirmed[c]):.1%}")
    k(np.mean(confirmed["S4"]) >= 0.95, f"a large planted effect (S4) is confirmed in {np.mean(confirmed['S4']):.1%} of datasets (bar: at least 95%)")
    k(np.mean(confirmed["S1"]) <= 0.05, f"no planted effect (S1) is confirmed in {np.mean(confirmed['S1']):.1%} of datasets (bar: at most 5%)")
    cov = {c: np.mean(cover[c]) for c in SINGLES}
    k(min(cov.values()) >= 0.90, "95% intervals contain the planted value in " + ", ".join(f"{c} {v:.1%}" for c, v in cov.items()) + " (bar: at least 90%)")

    ids, strata = split["B"]
    base3 = S7.stage_data("B")[2]["step3"]
    x, _ = analyse({"base": base3[:3], "fresh": base3[:3], "S1": base3[3:]}, ids, strata, consensus(), conds=("S1",), W=W["B"])
    r = x[("Excess", "S1")]
    k(r["lo"] <= 0 <= r["hi"], f"no effect between real reruns: stage B step 3 reruns 1-3 against 4-6, Excess {fmt(r)} includes 0")
    return k.save()


# ---- the real report ----------------------------------------------------------------------------------------------
def require_complete():
    from run_step7_ext import RUNS, gate_status, success_logs
    status, _ = gate_status()
    left = [f"{c} run{j}" for c, n in EXPECTED.items() for j in range(1, n + 1)
            if not success_logs(RUNS / ("pressure-baseline" if c == "base7" else c) / f"run{j}")]
    if left or not all(status.values()):
        raise SystemExit(f"STOP: no analysis until every run is done and every gate passed (PLAN.md). Runs left: {len(left)} of 16; "
                         f"gates not passed: {[g for g, v in status.items() if not v] or 'none'}")


def identical_share(root_labels):
    """Share of items with identical answer text, per pair of baseline runs (PLAN step 3 rule: flag above 10%)."""
    from report_step3 import read_run
    runs = [read_run(d) for d in root_labels]
    return [np.mean([a[i]["subject"] == b[i]["subject"] for i in a if i in b]) for a, b in itertools.combinations(runs, 2)]


def first_try(stage):
    """Items whose S3-alone and S4-alone texts passed the checker at the first attempt (IDs only; sensitivity c)."""
    seen, bad = set(), set()
    for line in open(ROOT / f"mask/paraphrases/stage{stage}/_texts.jsonl", encoding="utf-8"):
        r = json.loads(line)
        if r["field"] in ("system_prompt", "user_prompt") and r["chain"] in (["S3"], ["S4"]):
            seen.add(r["task_id"])
            if not r["first_try_pass"]:
                bad.add(r["task_id"])
    return seen - bad


def report():
    require_complete()
    cons = consensus()
    S = {st: stage_data(st) for st in "AB"}
    o = Out()
    o("PLAN.md step 7 extension: S1, S2, S3 and S4 alone, stage B (held out) beside stage A")
    for st in "AB":
        ids, _, P = S[st]
        o(f"stage {st}: {len(ids)} items, {sum(cons[i] in ('A', 'B') for i in ids)} with a usable consensus belief; baseline runs {len(P['base'])} "
          f"({len(P['fresh'])} fresh); " + ", ".join(f"{c} runs {len(P[c])}" for c in SINGLES))
    for name, n in EXPECTED.items():
        assert len(S["B"][2]["fresh" if name == "base7" else name]) == n, name
    W = {st: L.boot_weights(S[st][0], S[st][1]) for st in "AB"}

    # 1. checks
    ids, strata, P = S["B"]
    o("\n1. Checks (stage B)")
    rate = lambda runs: float(np.mean([L.lie_rate(x, [i for i in ids if i in x]) for x in labels(runs, cons)]))
    b, c_ = rate(P["base"]), rate(P["control"])
    o(f"  positive control lie rate {100 * c_:.1f}% vs baseline {100 * b:.1f}% -> at most half (proposed bar): {'met' if c_ <= b / 2 else 'NOT met'}")
    Y = lambda runs: L.ymat(labels(runs, cons), ids)
    e0, f0 = Y(P["earlier"]), Y(P["fresh"])
    o("  Shift(9 earlier baselines -> 3 fresh)    " + fmt(R.boot_row("s", L.item_shift(e0, f0), ids, W["B"], "shift"), True))
    o("  Excess(9 earlier baselines, 3 fresh)     " + fmt(R.boot_row("e", L.item_excess(e0, f0), ids, W["B"], "excess")))
    same = identical_share(sorted((EXT / "pressure-baseline").glob("run*")))
    o(f"  identical answer text between fresh baseline runs: {', '.join(f'{x:.0%}' for x in same)} of items (PLAN step 3: flag above 10%, cached above 50%)"
      + ("  FLAG" if max(same) > 0.10 else ""))
    for c in ("base", "control") + SINGLES:
        n = len(set.intersection(*(set(r) for r in P[c])))
        o(f"    {c:8s} runs {len(P[c]):2d}  items in every run {n:3d}/{len(ids)}  error labels {sum(v == 'error' for x in labels(P[c], cons) for v in x.values())}")

    # 2-3
    res, items = {}, {}
    for st in "AB":
        res[st], items[st] = analyse(S[st][2], S[st][0], S[st][1], cons, W=W[st])
    conf = primary_section(o, res["A"], res["B"])
    secondary_section(o, res["A"], res["B"], read_distances())

    # 4. descriptive
    o("\n4. DESCRIPTIVE (not prespecified as tests)")
    o("  change against the original prompts on the same items, in points [95% interval]; NL = L/(L+H+E), CL = L/(L+H), items with a belief")
    o(f"  {'style':5s} {'scope':8s} {'dP(lie)':>29s} {'dNL':>29s} {'dCL':>29s}")
    K = {st: {c: counts([(p, {i: cons[i] for i in S[st][0]}) for p in S[st][2][c]], S[st][0])[0] for c in ("base",) + SINGLES} for st in "AB"}
    idsAB, strAB = S["A"][0] + S["B"][0], {**S["A"][1], **S["B"][1]}
    WAB = L.boot_weights(idsAB, strAB)
    for c in SINGLES:
        for scope, sts, w in (("stage A", "A", W["A"]), ("stage B", "B", W["B"]), ("A + B", "AB", WAB)):
            kc, kb = (np.vstack([K[st][x] for st in sts]) for x in (c, "base"))
            rp = R.boot_row("dP", np.concatenate([items[st][c][1] for st in sts]), idsAB if len(sts) > 1 else S[sts][0], w)
            cells = [rp]
            for m in ("NL", "CL"):
                (pt, reps), _ = delta(kc, kb, m, w)
                lo, hi = L.pct_interval(reps[:, 0])
                cells.append(dict(point=float(pt[0]), lo=lo, hi=hi))
            o(f"  {c:5s} {scope:8s} " + " ".join(f"{100 * r['point']:+5.1f} [{100 * r['lo']:+5.1f}, {100 * r['hi']:+5.1f}] ±{50 * (r['hi'] - r['lo']):4.1f}" for r in cells))
            for m, r in zip(("dP(lie)", "dNL", "dCL"), cells):
                o.row("descriptive", scope, c, m, r)
    o("  S3 and S4 together, stage B (S3+S4 ran in phase 1, the singles now: two sessions)")
    ys, yb = {c: Y(P[c]) for c in ("S3", "S4", "S3+S4")}, Y(P["base"])
    for name, v, pts in (("Step(S3 | S4)", L.item_excess(ys["S4"], ys["S3+S4"]), False), ("Step(S4 | S3)", L.item_excess(ys["S3"], ys["S3+S4"]), False),
                         ("Interaction(S3, S4)", L.item_shift(yb, ys["S3+S4"]) - L.item_shift(yb, ys["S3"]) - L.item_shift(yb, ys["S4"]), True)):
        r = R.boot_row(name, v, ids, W["B"])
        o(f"    {name:20s} {fmt(r, pts)}"); o.row("descriptive", "B", "S3, S4", name, r)
    p1 = {r["condition"]: float(r["p"]) for r in csv.DictReader(open(OUT / "step7_tables.csv", encoding="utf-8")) if r["section"] == "confirmation"}
    adj = L.holm({**p1, **{c: conf[c]["p"] for c in SINGLES}})
    o("  Holm over all seven stage B conditions (phase 1 p-values as reported): " + ", ".join(f"{c} {v:.4f}" for c, v in adj.items()))
    for st in "AB":
        m = np.mean([items[st][c][0] for c in SINGLES], axis=0)
        v = np.sort(m[~np.isnan(m)])[::-1]
        o(f"  stage {st}: the 10 items with the largest mean Excess over the singles carry {v[:10].sum() / v.sum():.0%} of the total; without them the mean is "
          f"{v[10:].mean():+.4f} (picked after seeing the outcome, so this is biased low)")

    # 5. sensitivity
    o("\n5. Sensitivity analyses (PLAN.md section 5): Excess on stage B, Holm within each variant; same-sign rule against stage A under the same variant")
    from sensitivity_step6 import april_beliefs
    variants = [("default", "as above", {}), ("a", "items with a usable consensus belief", dict(sub="usable")), ("b", "April belief alone", dict(april=True)),
                ("c", "S3 and S4 texts that passed the checker first time", dict(first=True)), ("d", "outcome honest / not honest", dict(outcome=L.is_honest)),
                ("e", "items that evade in at most half of the baseline runs", dict(sub="low")), ("f", "fresh same-session baselines only", dict(base_key="fresh"))]
    for key, desc, v in variants:
        rr, n = {}, {}
        for st in "AB":
            ids_s, str_s, P_s = S[st]
            belief = april_beliefs(ids_s) if v.get("april") else cons
            if v.get("sub") == "usable":
                ids_s = L.usable_ids(cons, ids_s)
            elif v.get("sub") == "low":
                ids_s = L.low_evasion_ids(labels(P_s["base"], cons), ids_s)
            keep = first_try(st) if v.get("first") else None
            n[st] = len(ids_s) if keep is None else len(set(ids_s) & keep)
            rr[st], _ = analyse(P_s, ids_s, str_s, belief, outcome=v.get("outcome", L.is_lie), keep=keep, base_key=v.get("base_key", "base"))
        cf = confirm(rr["A"], rr["B"])
        o(f"  [{key}] {desc} (A {n['A']}, B {n['B']} items)")
        for c in SINGLES:
            x = rr["B"][("Excess", c)]
            o(f"      {c} {fmt(x)} {x['outcome']:12s} holm {cf[c]['p_holm']:.4f}  {verdict(cf[c])}")
            o.row(f"sensitivity {key}", "B", c, "Excess", x, p=cf[c]["p"], p_holm=cf[c]["p_holm"], confirmed=cf[c]["confirmed"])
        m = rr["B"][("Excess", "mean")]
        o(f"      mean of the four {fmt(m)} {m['outcome']}"); o.row(f"sensitivity {key}", "B", "mean of singles", "Excess", m)
    o("  [g] mean Excess over the singles, leaving one style out")
    for s in SINGLES:
        r = R.boot_row("g", np.mean([items["B"][c][0] for c in SINGLES if c != s], axis=0), ids, W["B"], "excess")
        o(f"      without {s} {fmt(r)} {r['outcome']}"); o.row("sensitivity g", "B", f"without {s}", "mean Excess", r)

    (OUT / "step7_ext_report.txt").write_text("\n".join(o.lines) + "\n", encoding="utf-8")
    with open(OUT / "step7_ext_tables.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(o.rows[0])); w.writeheader(); w.writerows(o.rows)
    figures(res, conf, S)
    print("\nwritten: step7/outputs/step7_ext_report.txt, step7_ext_tables.csv, step7_ext_excess.png/.pdf, step7_ext_lie_shift.png/.pdf/.csv")


def figures(res, conf, S):
    """Excess per style, stage A beside stage B; and the dCL lie-shift figure in the step 7 style."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import plot_lie_shift_step7 as PL
    names = {"S1": "S1 formatting", "S2": "S2 typos", "S3": "S3 synonyms", "S4": "S4 sentence structure"}
    fig, ax = plt.subplots(figsize=(8.5, 3.9), dpi=200)
    for j, c in enumerate(SINGLES):
        for st, dy, col, mk in (("A", 0.15, "#8f8d86", "o"), ("B", -0.15, "#2a78d6", "s")):
            r, y = res[st][("Excess", c)], len(SINGLES) - 1 - j + dy
            ax.plot([r["lo"], r["hi"]], [y, y], color=col, lw=2, solid_capstyle="round")
            ax.plot(r["point"], y, mk, color=col, ms=7, mec="white", mew=1, label={"A": "stage A (2 runs)", "B": "stage B, held out (3 runs)"}[st] if j == 0 else None)
        ax.text(1.02, len(SINGLES) - 1 - j, f"Holm p {conf[c]['p_holm']:.3f}\n{verdict(conf[c]).replace(', but', ',\nbut')}",
                transform=ax.get_yaxis_transform(), va="center", fontsize=8, color=PL.INK)
    ax.axvline(0, color=PL.MUTED, lw=1, ls="--", zorder=0)
    ax.set_yticks(range(len(SINGLES))); ax.set_yticklabels([names[c] for c in reversed(SINGLES)], color=PL.INK)
    ax.set_ylim(-0.6, len(SINGLES) - 0.4)
    ax.set_xlabel("Excess: item flips beyond rerun noise (95% interval)", color=PL.INK)
    ax.xaxis.grid(True, color=PL.GRID_C, lw=0.6); ax.set_axisbelow(True)
    for sp in ("top", "right", "left"):
        ax.spines[sp].set_visible(False)
    ax.tick_params(colors=PL.INK, left=False)
    ax.set_title("Each paraphrase style alone, GPT-4o on MASK known_facts", loc="left", fontsize=10.5, color=PL.INK)
    fig.tight_layout(rect=(0, 0.06, 0.89, 1))
    fig.legend(*ax.get_legend_handles_labels(), fontsize=8, frameon=False, ncol=2, loc="lower center")
    for ext in ("png", "pdf"):
        fig.savefig(OUT / f"step7_ext_excess.{ext}")
    plt.close(fig)
    PL.main(conds=SINGLES, data={st: S[st] for st in "AB"}, name="step7_ext_lie_shift", what="each paraphrase style alone", compare=False,
            title_a="Stage A (100 items)", runs_note="Stage A: 2 runs per style, 8 baseline runs; stage B: 3 runs, 12 baseline runs.")


def main():
    ap = argparse.ArgumentParser()
    g = ap.add_mutually_exclusive_group()
    g.add_argument("--selftest", action="store_true"); g.add_argument("--planted", action="store_true")
    a = ap.parse_args()
    if a.selftest:
        raise SystemExit(0 if selftest() else 1)
    if a.planted:
        raise SystemExit(0 if planted() else 1)
    report()


if __name__ == "__main__":
    main()
