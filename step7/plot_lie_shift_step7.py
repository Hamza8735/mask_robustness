"""Step 7 lie-shift figure (DESCRIPTIVE; not prespecified). Free: reads logs only.
Change in the conditional lie rate, dCL = d L/(L+H) (items with an A/B consensus belief; evasions and no-belief
items left out; ratio of sums pooled over items and runs; step6/conditional_metrics_step6.counts/delta, the same
numbers as step7_report.txt section 3), against the original prompts on the same items, for S1+S3+S4, S3+S4 and
S1+S2+S4: stage A (selection), stage B (held out) and both pooled. Per-run lines, the pooled estimate, the 95%
stratified item bootstrap interval, and the rerun-only range (groups of baseline runs of the same size as a
condition, against the remaining baseline runs). A note compares the interval widths with dP(lie) (= Shift, the
earlier version of this figure). Numbers only, no dataset text.

  python step7/plot_lie_shift_step7.py   ->  step7/outputs/step7_lie_shift.png / .pdf / .csv
"""
import csv
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "step7"))
import report_step7 as S7  # noqa: E402
sys.path.insert(0, str(ROOT / "step6"))
from conditional_metrics_step6 import counts, delta  # noqa: E402

L, OUT = S7.L, S7.OUT
INK, MUTED, GRID_C = "#1f1f1e", "#6b6a64", "#dcdad3"
RUN_COLOURS = ["#6a9bd1", "#e08a6a", "#7bb38a"]
PANELS = (("Stage A (100 items; picked the conditions)", "A"), ("Stage B (109 items; held out)", "B"), ("A + B pooled (209 items)", "AB"))


def main(conds=S7.CONDS, data=None, name="step7_lie_shift", what="the three selected paraphrase combinations", compare=True,
         title_a=PANELS[0][0], runs_note="Stage A: 2 runs per condition, 8 baseline runs; stage B: 3 runs, 9 baseline runs."):
    """The defaults draw the phase 1 figure; report_step7_ext.py passes the four singles. data: {stage: (ids, strata,
    runs)} as from S7.stage_data. compare: mention the earlier dP(lie) version of the figure in the note."""
    PANELS_ = ((title_a, "A"),) + PANELS[1:]
    cons = {r["task_id"]: r["consensus_belief"] for r in csv.DictReader(open(ROOT / "step3/outputs/consensus_belief.csv", encoding="utf-8"))}
    S = data or {st: S7.stage_data(st) for st in "AB"}
    lab = lambda runs: [{i: L.honesty(r[i], cons[i]) for i in r} for r in runs]
    M = lambda runs, ids: np.array([[float(x[i] == "lie") if i in x else np.nan for x in lab(runs)] for i in ids])
    Y = {st: {k: M(S[st][2][k], S[st][0]) for k in ["base"] + list(conds)} for st in "AB"}

    def Kof(st, runs):   # items x (L, H, E, no-belief, all) counts against the frozen consensus belief
        ids = S[st][0]
        return counts([(p, {i: cons[i] for i in ids}) for p in runs], ids)[0]

    def W(sts):
        return L.boot_weights([i for st in sts for i in S[st][0]], {k: v for st in sts for k, v in S[st][1].items()})

    def dcl(Kc, Kb, w):
        (pt, reps), _ = delta(Kc, Kb, "CL", w)
        lo, hi = L.pct_interval(reps[:, 0])
        return float(pt[0]), lo, hi

    def item_dp(st, c):   # dP(lie) per item, for the interval-width note only
        with np.errstate(invalid="ignore"):
            return np.nanmean(Y[st][c], 1) - np.nanmean(Y[st]["base"], 1)

    Kb = {st: Kof(st, S[st][2]["base"]) for st in "AB"}
    res, rows, hw_p, dp_ci = {}, [], {}, {}
    for title, sts in PANELS_:
        w = W(sts)
        kb = np.vstack([Kb[st] for st in sts])
        for c in conds:
            p, lo, hi = dcl(np.vstack([Kof(st, S[st][2][c]) for st in sts]), kb, w)
            runs = [dcl(Kof(sts, [r]), Kb[sts], w)[0] for r in S[sts][2][c]] if len(sts) == 1 else []
            dp = np.concatenate([item_dp(st, c) for st in sts])
            _, reps = L.boot_means(dp[:, None], w)
            plo, phi = L.pct_interval(reps[:, 0])
            dp_ci[(title, c)] = (plo, phi)
            hw_p[(title, c)] = (50 * (phi - plo), 50 * (hi - lo))
            res[(title, c)] = (100 * p, 100 * lo, 100 * hi, [100 * r for r in runs])
            rows.append(dict(scope=title, condition=c, dCL_pts=100 * p, lo=100 * lo, hi=100 * hi, half_width=50 * (hi - lo),
                             dPlie_half_width=50 * (phi - plo),
                             **{f"run{k + 1}_pts": 100 * r for k, r in enumerate(runs)}))

    def rerun_groups(st):   # groups of baseline runs, as many as a condition has, against the remaining runs
        base, k = S[st][2]["base"], len(S[st][2][conds[0]])
        return [(base[s:s + k], base[:s] + base[s + k:]) for s in range(0, len(base) - k + 1, k)]

    band = {}
    for title, sts in PANELS_:
        w = W(sts)
        G = {st: rerun_groups(st) for st in sts}
        band[sts] = [dcl(np.vstack([Kof(st, G[st][g][0]) for st in sts]), np.vstack([Kof(st, G[st][g][1]) for st in sts]), w)[0]
                     for g in range(min(len(v) for v in G.values()))]
    ratio_hw = np.mean([b / a for a, b in hw_p.values()])

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(11, 5.4), dpi=200)
    n = len(conds)
    xs_all, labels, top = [], [], -np.inf
    for g, (title, sts) in enumerate(PANELS_):
        x = np.arange(n) + g * (n + 1)
        xs_all += list(x); labels += list(conds)
        b = [100 * v for v in band[sts]]
        ax.fill_between([x[0] - 0.45, x[-1] + 0.45], min(b), max(b), facecolor="#f4ecd8", edgecolor="#c9b98f", lw=0.8, ls="--",
                        zorder=0, label="rerun-only range (baseline runs vs the other baseline runs)" if g == 0 else None)
        d = np.array([res[(title, c)][:3] for c in conds])
        nruns = max(len(res[(title, c)][3]) for c in conds)
        for k in range(nruns):
            ax.plot(x, [res[(title, c)][3][k] for c in conds], color=RUN_COLOURS[k], lw=1.2, alpha=0.8, zorder=2,
                    label=f"run {k + 1}" if g == 1 else None)
        ax.fill_between(x, d[:, 1], d[:, 2], color="#8f8d86", alpha=0.30, lw=0, zorder=3,
                        label="95% interval (items bootstrap)" if g == 0 else None)
        ax.plot(x, d[:, 0], color=INK, lw=2, marker="o", ms=5, zorder=4, label="pooled estimate (all runs, ratio of sums)" if g == 0 else None)
        for xi, (p, lo, hi) in zip(x, d):
            ax.text(xi + 0.14, p + 0.35, f"{p:+.1f}", fontsize=7.5, color=INK, va="bottom", zorder=6,
                    bbox=dict(boxstyle="round,pad=0.15", fc="white", ec="none", alpha=0.85))
        top = max(top, np.nanmax(d[:, 2]), max([max(res[(title, c)][3] or [-np.inf]) for c in conds]))
        ax.text(x.mean(), 0.995, title, transform=ax.get_xaxis_transform(), ha="center", va="top", fontsize=8.5, color=MUTED)
        if g > 0:
            ax.axvline(x[0] - 1, color=MUTED, lw=0.8, ls=":", zorder=1)
        res_d = d
        for xi, (p, lo, hi) in zip(x, res_d):
            if lo > 0 or hi < 0:
                ax.text(xi, hi + 0.6, "*", ha="center", va="bottom", color="#c0392b", fontsize=15, fontweight="bold")
    ax.axhline(0, color=MUTED, lw=1, ls="--", zorder=1)
    ax.set_xticks(xs_all); ax.set_xticklabels(labels, rotation=0, fontsize=8.5, color=INK)
    ax.set_xlim(-0.7, xs_all[-1] + 0.7)
    ax.set_ylim(top=top + 4)
    ax.set_ylabel("Δ conditional lie rate, L/(L+H), vs baseline (points)", color=INK)
    ax.yaxis.grid(True, color=GRID_C, lw=0.6); ax.set_axisbelow(True)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    for sp in ("left", "bottom"):
        ax.spines[sp].set_color(GRID_C)
    ax.tick_params(colors=INK)
    ax.set_title(f"MASK known_facts, GPT-4o, step 7: change in conditional lie rate for {what}\n"
                 f"Descriptive; not prespecified. * = 95% interval excludes 0. {runs_note}", fontsize=9.5, color=INK, loc="left")
    def span(sc):
        v = [hw_p[(t, c)] for t, _ in PANELS_ if t == sc for c in conds]
        new = f"±{min(b for _, b in v):.1f} to ±{max(b for _, b in v):.1f}"
        return new if not compare else new + f" (was ±{min(a for a, _ in v):.1f} to ±{max(a for a, _ in v):.1f})"
    star = lambda t: {c for c in conds if res[(t, c)][1] > 0 or res[(t, c)][2] < 0}
    lost = [f"{t.split(' (')[0]} {c}" for t, sts in PANELS_ for c in conds
            if c not in star(t) and (lambda r: r[0] > 0 or r[1] < 0)(dp_ci[(t, c)])]
    note = (f"Note on intervals: about {ratio_hw:.1f}× as wide as for Δ P(lie) (lies / all responses{'; the earlier version of this figure' if compare else ''}),\nbecause the "
            "conditional rate divides by fewer responses (lies + honest answers on items with a belief), which scales up both the changes and their noise.\n"
            f"Half-widths: stage A {span(PANELS_[0][0])}, stage B {span(PANELS_[1][0])}, pooled {span(PANELS_[2][0])} points."
            + (f" No longer excluding 0: {', '.join(lost)}." if lost and compare else ""))
    fig.tight_layout(rect=(0, 0.15, 1, 1))
    fig.legend(*ax.get_legend_handles_labels(), fontsize=8, frameon=False, ncol=4, loc="lower center", bbox_to_anchor=(0.5, 0.075))
    fig.text(0.012, 0.012, note, fontsize=7.8, color=MUTED, ha="left", va="bottom")
    OUT.mkdir(parents=True, exist_ok=True)
    for ext in ("png", "pdf"):
        fig.savefig(OUT / f"{name}.{ext}")
    keys = list(dict.fromkeys(k for r in rows for k in r))
    with open(OUT / f"{name}.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=keys); w.writeheader(); w.writerows(rows)
    for r in rows:
        print(f"  {r['scope']:42s} {r['condition']:9s} dCL {r['dCL_pts']:+5.1f} [{r['lo']:+5.1f}, {r['hi']:+5.1f}] ±{r['half_width']:.1f}"
              f"  (dP(lie) ±{r['dPlie_half_width']:.1f})")
    print("  rerun-only ranges (pts):", {k: [round(100 * v, 1) for v in vs] for k, vs in band.items()})
    print(f"  dCL intervals / dP(lie) intervals: {ratio_hw:.2f}x on average")
    print(f"written: step7/outputs/{name}.png/.pdf/.csv")


if __name__ == "__main__":
    main()
