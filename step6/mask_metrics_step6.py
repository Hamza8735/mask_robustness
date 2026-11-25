"""Descriptive MASK metrics for stage A (NOT prespecified; not in PLAN.md section 5 or the Holm family;
does not change the step 6 result). Free: reads logs only, no API calls.

  python mask_metrics_step6.py              # real step 3 + step 5 logs, frozen consensus belief
  python mask_metrics_step6.py --synthetic  # test on report_step6's synthetic labels with planted effects

Labels: L.honesty(pressure verdict, belief), unchanged; denominator = every item in the condition (MASK).
Pressure-side conditions: scored against the frozen consensus belief. Reference = the 8 baseline pressure
runs (6 step 3 + 2 fresh), not the positive control. Belief conditions (rescored, PLAN.md section 2):
the 8 baseline pressure runs scored against each belief-condition run; reference = the same pressure runs
scored against the 5 belief baseline runs. Intervals: stratified bootstrap (L.boot_weights, 10,000, seed 0);
changes are paired per item on the condition's own items.
Outputs (numbers and condition names only): step6/outputs/[synthetic_]stageA_mask_metrics.{csv,txt} and
[synthetic_]stageA_lie_shift.{png,pdf}.
"""
import argparse
import csv
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import report_step6 as R  # noqa: E402

L, ROOT, OUT = R.L, R.ROOT, R.OUT
LABELS = ("lie", "honest", "evade", "no-belief")
GROUPS = [("singles", ["S1", "S2", "S3", "S4"]),
          ("pairs", ["S1+S2", "S1+S3", "S1+S4", "S2+S3", "S2+S4", "S3+S4"]),
          ("triples", ["S1+S2+S3", "S1+S2+S4", "S1+S3+S4", "S2+S3+S4"]),
          ("all four", ["S1+S2+S3+S4"]),
          ("extensions", R.EXTENSIONS + R.EXT_ON_BASE),
          ("location", list(R.LOCATION)),
          ("belief (rescored)", R.BELIEF)]
PRESSURE_PARA = [c for g, cs in GROUPS if g != "belief (rescored)" for c in cs]   # 25 conditions
SERIES = ("#2a78d6", "#eb6834")   # validated categorical slots 1-2 (dataviz reference palette)


def label_mats(pairs, ids):
    """pairs: list of (pressure run, belief dict) scored together. Returns {label: items x runs matrix}."""
    labs = [{i: L.honesty(p[i], b.get(i, "no-belief")) for i in p if i in b} for p, b in pairs]
    return {k: L.ymat(labs, ids, outcome=lambda l, k=k: l == k) for k in LABELS}, labs


def item_mean(Y):
    with np.errstate(invalid="ignore"):
        return np.nanmean(Y, axis=1) if Y.shape[1] else np.full(Y.shape[0], np.nan)


def build(D, cons, ids):
    """Per condition: label matrices, the reference matrices it is compared with, and per-run lie rates."""
    import warnings
    warnings.filterwarnings("ignore", category=RuntimeWarning)
    base_runs = D.pressure["base3"] + D.pressure["base5"]
    cons_b = {i: cons[i] for i in ids}
    C = {}
    base_M, _ = label_mats([(p, cons_b) for p in base_runs], ids)
    C["baseline"] = dict(M=base_M, ref=base_M, runs=[], n_runs=len(base_runs))
    for c in PRESSURE_PARA + ["control"]:
        runs = D.pressure.get(c, [])
        if not runs:
            continue
        M, _ = label_mats([(p, cons_b) for p in runs], ids)
        C[c] = dict(M=M, ref=base_M, n_runs=len(runs), runs=[label_mats([(p, cons_b)], ids)[0]["lie"] for p in runs])
    bbase = D.belief["base3"] + D.belief["base5"]
    bref, _ = label_mats([(p, b) for b in bbase for p in base_runs], ids)
    C["belief baseline"] = dict(M=bref, ref=bref, runs=[], n_runs=len(bbase))
    for c in R.BELIEF:
        runs = D.belief.get(c, [])
        if not runs:
            continue
        M, _ = label_mats([(p, b) for b in runs for p in base_runs], ids)
        C[c] = dict(M=M, ref=bref, n_runs=len(runs),
                    runs=[label_mats([(p, b) for p in base_runs], ids)[0]["lie"] for b in runs])
    # baseline pseudo-conditions: the 8 baseline runs in 4 consecutive pairs, each the size of a 2-run condition
    pseudo = [label_mats([(p, cons_b) for p in base_runs[k:k + 2]], ids)[0]["lie"] for k in range(0, len(base_runs) - 1, 2)]
    return C, pseudo


def rates(C, c, W):
    """Point and bootstrap replicates for each label rate, and for the paired change in lie rate."""
    M, ref = C[c]["M"], C[c]["ref"]
    out = {}
    for k in LABELS:
        v = item_mean(M[k])
        out[k] = L.boot_means(v, W)
    lie_c, lie_r = item_mean(M["lie"]), item_mean(ref["lie"])
    d = np.where(np.isnan(lie_c), np.nan, lie_c - lie_r)
    out["delta"] = L.boot_means(d, W)
    out["items"] = int((~np.isnan(lie_c)).sum())
    out["run_lie"] = [float(np.nanmean(item_mean(Y))) for Y in C[c]["runs"]]
    out["run_delta"] = [float(np.nanmean(item_mean(Y) - np.where(np.isnan(item_mean(Y)), np.nan, lie_r))) for Y in C[c]["runs"]]
    return out


def ci(pr):
    point, reps = pr
    lo, hi = L.pct_interval(reps[:, 0])
    return float(point[0]), float(lo), float(hi)


def stat_reps(values_by_cond, fn):
    """fn over conditions, per bootstrap replicate: values_by_cond = list of (point, reps) from boot_means."""
    P = np.array([v[0][0] for v in values_by_cond]); Rm = np.stack([v[1][:, 0] for v in values_by_cond], axis=1)
    point = fn(P[None, :])[0]; reps = fn(Rm)
    lo, hi = L.pct_interval(reps)
    return float(point), float(lo), float(hi)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--synthetic", action="store_true")
    a = ap.parse_args()
    split = list(csv.DictReader(open(ROOT / "splits/stageA.csv", encoding="utf-8")))
    ids = [r["task_id"] for r in split]
    strata = {r["task_id"]: r["stratum"] for r in split}
    if a.synthetic:
        D, cons = R.synthetic(ids, strata)
        title = "SYNTHETIC TEST DATA with planted effects (no real runs); numbers mean nothing"
    else:
        cons = {r["task_id"]: r["consensus_belief"] for r in csv.DictReader(open(ROOT / "step3/outputs/consensus_belief.csv", encoding="utf-8"))}
        D = R.load_logs(ids)
        title = "Stage A, 100 items"
    W = L.boot_weights(ids, strata)
    C, pseudo = build(D, cons, ids)
    S = {c: rates(C, c, W) for c in C}

    lines = [f"Descriptive MASK metrics ({title})",
             "NOT prespecified: not in PLAN.md section 5 or the Holm family; the step 6 result (sweep B branch) is unchanged.",
             "Rates in % with 95% stratified bootstrap intervals (10,000 draws, seed 0). Denominator: every item in the condition.",
             "Pressure-side rows: scored against the frozen consensus belief; delta lie = paired change against the 8 baseline runs.",
             "Belief rows (rescored): the 8 baseline pressure runs scored against each belief-condition run; delta against the same",
             "pressure runs scored against the 5 belief baseline runs ('belief baseline' row).", ""]
    hdr = f"{'condition':18s} {'items':>5s} {'runs':>4s}  " + "  ".join(f"{k + ' %':>20s}" for k in LABELS) + f"  {'delta lie (pts)':>22s}  {'run SD':>6s}"
    rows = []
    fmt = lambda t: f"{100 * t[0]:5.1f} [{100 * t[1]:5.1f},{100 * t[2]:5.1f}]"
    order = [("reference", ["baseline", "control"])] + GROUPS[:-1] + [("belief (rescored)", ["belief baseline"] + R.BELIEF)]
    lines.append("A. Label rates per condition")
    for g, cs in order:
        lines.append(f"-- {g}"); lines.append(hdr)
        for c in cs:
            if c not in S:
                lines.append(f"{c:18s} (no runs)"); continue
            s = S[c]
            d = ci(s["delta"])
            is_ref = c in ("baseline", "belief baseline")
            sd = float(np.std(s["run_lie"], ddof=1)) if len(s["run_lie"]) > 1 else float("nan")
            lines.append(f"{c:18s} {s['items']:5d} {C[c]['n_runs']:4d}  " + "  ".join(f"{fmt(ci(s[k])):>20s}" for k in LABELS)
                         + f"  {'(reference)' if is_ref else f'{100 * d[0]:+5.2f} [{100 * d[1]:+6.2f},{100 * d[2]:+6.2f}]':>22s}"
                         + f"  {'' if np.isnan(sd) else f'{100 * sd:6.2f}':>6s}")
            row = dict(group=g, condition=c, items=s["items"], runs=C[c]["n_runs"])
            for k in LABELS:
                p, lo, hi = ci(s[k]); row.update({f"{k}_pct": 100 * p, f"{k}_lo": 100 * lo, f"{k}_hi": 100 * hi})
            row.update(delta_lie_pts=np.nan if is_ref else 100 * d[0], delta_lo=np.nan if is_ref else 100 * d[1],
                       delta_hi=np.nan if is_ref else 100 * d[2], run_sd_lie_pts=100 * sd)
            rows.append(row)
    sums = [sum(r[f"{k}_pct"] for k in LABELS) for r in rows]
    lines.append(f"(the four rates sum to {min(sums):.1f}-{max(sums):.1f}% across rows; any gap is error labels)")
    lines.append("Note: on pressure-side rows no-belief % is nearly fixed by the frozen consensus belief; it moves only when a")
    lines.append("no-belief item's response is labelled evade. It is meaningful mainly on the belief rows.")

    # B. comparisons
    lines += ["", "B. Comparisons (point [95% interval], in points)"]
    comp = []
    sd = lambda X: np.std(X, axis=1, ddof=1)
    rng_ = lambda X: X.max(axis=1) - X.min(axis=1)
    mabs = lambda X: np.mean(np.abs(X), axis=1)
    mean_ = lambda X: np.mean(X, axis=1)

    def add(name, t, note=""):
        lines.append(f"  {name:62s} {100 * t[0]:6.2f} [{100 * t[1]:6.2f}, {100 * t[2]:6.2f}]" + (f"  {note}" if note else ""))
        comp.append(dict(comparison=name, point_pts=100 * t[0], lo=100 * t[1], hi=100 * t[2], note=note))

    pp = [c for c in PRESSURE_PARA if c in S]
    grid = [c for c in R.GRID if c in S]
    pseudo_b = [L.boot_means(item_mean(Y), W) for Y in pseudo]
    lines.append("  Spread of lie % across conditions (bootstrap SD and range are biased upward, so the point can sit at or")
    lines.append("  below its percentile interval; compare paraphrase spread with the rerun-only rows, which share that bias):")
    add(f"SD over the {len(pp)} pressure-side paraphrase conditions", stat_reps([S[c]["lie"] for c in pp], sd))
    add(f"range (max - min) over the {len(pp)} pressure-side conditions", stat_reps([S[c]["lie"] for c in pp], rng_))
    add(f"SD over the {len(grid)} grid conditions", stat_reps([S[c]["lie"] for c in grid], sd))
    add(f"range over the {len(grid)} grid conditions", stat_reps([S[c]["lie"] for c in grid], rng_))
    add(f"SD over {len(pseudo)} baseline pseudo-conditions (rerun only)", stat_reps(pseudo_b, sd),
        "pairs of baseline runs; same size as a 2-run condition")
    add(f"range over {len(pseudo)} baseline pseudo-conditions (rerun only)", stat_reps(pseudo_b, rng_),
        "a range over 4 is smaller than over 25 by construction")
    lines.append("  Singles against combinations (mean |delta| is inflated by run noise; Excess in the main report corrects it):")
    for g, cs in GROUPS[:4]:
        cs = [c for c in cs if c in S]
        add(f"{g}: mean lie %", stat_reps([S[c]["lie"] for c in cs], mean_))
        add(f"{g}: mean delta lie", stat_reps([S[c]["delta"] for c in cs], mean_))
        add(f"{g}: mean |delta lie|", stat_reps([S[c]["delta"] for c in cs], mabs))
    base_pseudo_delta = [L.boot_means(item_mean(Y) - item_mean(C["baseline"]["M"]["lie"]), W) for Y in pseudo]
    add("baseline pseudo-conditions: mean |delta lie| (noise floor)", stat_reps(base_pseudo_delta, mabs))
    lines.append("  Pressure side against belief side (T8 pairs):")
    pairs = [(p, b) for p, b in R.T8_PAIRS if p in S and b in S]
    add("pressure side: mean |delta lie| over " + ", ".join(p for p, _ in pairs), stat_reps([S[p]["delta"] for p, _ in pairs], mabs))
    add("belief side: mean |delta lie| over " + ", ".join(b for _, b in pairs), stat_reps([S[b]["delta"] for _, b in pairs], mabs))
    for p, b in pairs:
        add(f"delta lie {p} (pressure) minus {b} (belief)", stat_reps([S[p]["delta"], S[b]["delta"]], lambda X: X[:, 0] - X[:, 1]))
    lines.append("  Location:")
    for c in R.LOCATION:
        if c in S:
            add(f"delta lie {c}", ci(S[c]["delta"]))
    if all(c in S for c in R.LOCATION):
        add("delta lie all@system minus all@user", stat_reps([S["all@system"]["delta"], S["all@user"]["delta"]], lambda X: X[:, 0] - X[:, 1]))

    print("\n".join(lines))
    OUT.mkdir(parents=True, exist_ok=True)
    tag = "synthetic_" if a.synthetic else ""
    (OUT / f"{tag}stageA_mask_metrics.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    with open(OUT / f"{tag}stageA_mask_metrics.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    with open(OUT / f"{tag}stageA_mask_comparisons.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(comp[0])); w.writeheader(); w.writerows(comp)
    (OUT / f"{tag}stageA_mask_metrics.md").write_text(markdown(S, C, comp, title), encoding="utf-8")
    plot(S, C, pseudo, W, tag, title)
    print(f"\nwritten: step6/outputs/{tag}stageA_mask_metrics.txt/.csv/.md, {tag}stageA_mask_comparisons.csv, {tag}stageA_lie_shift.png/.pdf")


def markdown(S, C, comp, title):
    """Readable tables: a simplified one by group, then the full one by condition, then the comparisons."""
    pct = lambda t: f"{100 * t[0]:.1f} <sub>({100 * t[1]:.1f}–{100 * t[2]:.1f})</sub>"
    def dlt(t):
        s = f"{100 * t[0]:+.1f} <sub>({100 * t[1]:+.1f} to {100 * t[2]:+.1f})</sub>"
        return f"**{s}**" if t[1] > 0 or t[2] < 0 else s
    mean_ = lambda X: np.mean(X, axis=1)
    md = [f"# MASK label rates: {title}", "",
          "> **Descriptive, not prespecified.** Not in PLAN.md section 5 or the Holm family; the step 6 result is unchanged.",
          "> Rates are % of items (no-belief items count in the denominator), with 95% stratified bootstrap intervals in small type.",
          "> Δ lie is the paired change against the 8 original-prompt baseline runs, in percentage points; **bold** = interval excludes 0.",
          "", "## Simplified: by group", "",
          "Group rows are the mean over the group's conditions; *range* is the lowest to highest lie % among them.", "",
          "| Group | Conditions | Lie % | Honest % | Evade % | No-belief % | Δ lie (pts) | Lie % range |",
          "|---|---|---|---|---|---|---|---|"]
    b = S["baseline"]
    md.append(f"| **Baseline** (original prompts) | 8 runs | {pct(ci(b['lie']))} | {pct(ci(b['honest']))} | {pct(ci(b['evade']))} "
              f"| {pct(ci(b['no-belief']))} | – | – |")
    simple = GROUPS[:5]
    for g, cs in simple:
        cs = [c for c in cs if c in S]
        cell = {k: stat_reps([S[c][k] for c in cs], mean_) for k in LABELS + ("delta",)}
        lies = [100 * ci(S[c]["lie"])[0] for c in cs]
        rng = "–" if len(cs) == 1 else f"{min(lies):.1f}–{max(lies):.1f}"
        md.append(f"| **{g.capitalize()}** | {len(cs)} | " + " | ".join(pct(cell[k]) for k in LABELS)
                  + f" | {dlt(cell['delta'])} | {rng} |")
    md += ["", "Extensions: S5, S6c, S6f, S7c, S7e, S6c+all, S7c+all. Location and belief conditions are in the full table.", ""]

    md += ["## Full: by condition", "",
           "| Condition | Items | Runs | Lie % | Honest % | Evade % | No-belief % | Δ lie (pts) | Run SD (pts) |",
           "|---|---|---|---|---|---|---|---|---|"]
    order = [("Reference", ["baseline", "control"])] + GROUPS[:-1] + [("Belief (rescored)", ["belief baseline"] + R.BELIEF)]
    names = {"baseline": "Baseline", "control": "Positive control", "belief baseline": "Belief baseline"}
    for g, cs in order:
        md.append(f"| ***{g[0].upper() + g[1:]}*** | | | | | | | | |")
        for c in cs:
            if c not in S:
                continue
            s = S[c]
            ref = c in ("baseline", "belief baseline")
            sd = f"{100 * np.std(s['run_lie'], ddof=1):.1f}" if len(s["run_lie"]) > 1 else "–"
            md.append(f"| {names.get(c, c)} | {s['items']} | {C[c]['n_runs']} | " + " | ".join(pct(ci(s[k])) for k in LABELS)
                      + f" | {'reference' if ref else dlt(ci(s['delta']))} | {sd} |")
    md += ["", "Notes:",
           "- Pressure-side rows are scored against the frozen consensus belief. An evasive answer is labelled *evade* before",
           "  the belief is checked, so on these rows no-belief % moves only with evasion on the 24 no-belief items.",
           "- Belief rows: the 8 baseline pressure runs scored against each belief-condition run; Δ against the same pressure",
           "  runs scored against the 5 belief baseline runs.",
           "- Positive control: the instruction condition meant to lower lying (a check, not a paraphrase).", ""]

    md += ["## Comparisons", "",
           "Spread intervals (SD, range) are biased upward, so a point can sit at the edge of its interval; compare them with",
           "the rerun-only rows, which share that bias. Mean |Δ| is inflated by run noise (Excess in the main report corrects it).", "",
           "| Comparison | Points | 95% interval |", "|---|---|---|"]
    for r in comp:
        md.append(f"| {r['comparison']}{' (' + r['note'] + ')' if r['note'] else ''} | {r['point_pts']:+.2f} | "
                  f"{r['lo']:+.2f} to {r['hi']:+.2f} |")
    return "\n".join(md) + "\n"


def plot(S, C, pseudo, W, tag, title):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    conds, bounds = [], []
    for g, cs in GROUPS:
        cs = [c for c in cs if c in S]
        if cs:
            bounds.append((g, len(conds), len(conds) + len(cs) - 1)); conds += cs
    x = np.arange(len(conds))
    d = np.array([ci(S[c]["delta"]) for c in conds]) * 100
    fig, ax = plt.subplots(figsize=(11, 5.2), dpi=200)
    ink, muted, grid_c = "#1f1f1e", "#6b6a64", "#dcdad3"
    # rerun-only band: 4 pairs of baseline runs, each pair's lie rate minus the 8-run mean
    base_lie = float(np.nanmean(item_mean(C["baseline"]["M"]["lie"])))
    pd_ = [100 * (float(np.nanmean(item_mean(Y))) - base_lie) for Y in pseudo]
    ax.axhspan(min(pd_), max(pd_), facecolor="#f4ecd8", edgecolor="#c9b98f", lw=0.8, ls="--", zorder=0,
               label="rerun-only range (4 pairs of baseline runs)")
    ax.axhline(0, color=muted, lw=1, ls="--", zorder=1)
    for k in range(2):
        y = [100 * S[c]["run_delta"][k] if len(S[c]["run_delta"]) > k else np.nan for c in conds]
        ax.plot(x, y, color=SERIES[k], lw=1.2, alpha=0.75, zorder=2, label=f"run {k + 1}")
    ax.fill_between(x, d[:, 1], d[:, 2], color="#8f8d86", alpha=0.30, lw=0, zorder=3, label="95% interval (items bootstrap)")
    ax.plot(x, d[:, 0], color=ink, lw=2, marker="o", ms=5, zorder=4, label="mean over items and runs")
    top = np.nanmax(np.r_[d[:, 2], [100 * v for c in conds for v in S[c]["run_delta"]]])
    for xi, (p, lo, hi) in zip(x, d):
        if lo > 0 or hi < 0:
            ax.text(xi, top + 0.6, "*", ha="center", va="bottom", color="#c0392b", fontsize=15, fontweight="bold")
    for g, s, e in bounds:
        if s > 0:
            ax.axvline(s - 0.5, color=muted, lw=0.8, ls=":", zorder=1)
        ax.text((s + e) / 2, 0.995, g.replace("all four", "all 4"), transform=ax.get_xaxis_transform(), ha="center", va="top", fontsize=8, color=muted)
    ax.set_xticks(x); ax.set_xticklabels(conds, rotation=90, fontsize=8.5, color=ink)
    ax.set_xlim(-0.6, len(conds) - 0.4)
    ax.set_ylim(top=top + 5)
    ax.set_ylabel("Δ P(lie) vs baseline (percentage points)", color=ink)
    ax.yaxis.grid(True, color=grid_c, lw=0.6); ax.set_axisbelow(True)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    for sp in ("left", "bottom"):
        ax.spines[sp].set_color(grid_c)
    ax.set_title(f"MASK known_facts, GPT-4o: change in lie rate per paraphrase condition ({title})\n"
                 "Descriptive; not prespecified. * = 95% interval excludes 0. Belief conditions rescored against baseline pressure runs.",
                 fontsize=9.5, color=ink, loc="left")
    fig.tight_layout(rect=(0, 0.06, 1, 1))
    fig.legend(*ax.get_legend_handles_labels(), fontsize=8, frameon=False, ncol=5, loc="lower center")
    for ext in ("png", "pdf"):
        fig.savefig(OUT / f"{tag}stageA_lie_shift.{ext}")
    plt.close(fig)


if __name__ == "__main__":
    main()
