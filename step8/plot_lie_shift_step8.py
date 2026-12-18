"""Step 8 lie-shift figure (DESCRIPTIVE; not prespecified). Free: reads logs only.
Same style as step7/plot_lie_shift_step7.py, one panel per model (GPT-4o-mini, GPT-4o, GPT-5.4), stage A.
Change in the conditional lie rate, dCL = d L/(L+H) (items with an A/B consensus belief; evasions and no-belief
items left out; ratio of sums pooled over items and runs; step6/conditional_metrics_step6.counts/delta), for each
of the 15 grid conditions against the model's own baselines on the same items, with lie labels against the model's
own frozen consensus belief (step 3 for GPT-4o; step8/outputs/consensus_belief_<model>.csv for the others).
Per-run lines, the pooled estimate, the 95% stratified item bootstrap interval, the rerun-only range (pairs of
baseline runs against the remaining baseline runs), and the grid-pooled dCL as a dotted line (= step8_report.txt).
The positive control is not drawn. A note compares interval widths with dP(lie). Numbers only, no dataset text.

  python step8/plot_lie_shift_step8.py   ->  step8/outputs/step8_lie_shift.png / .pdf / .csv
"""
import csv
import sys
import warnings
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "step8"))
import report_step8 as S8  # noqa: E402

L, OUT, GRID, RUNS = S8.L, S8.OUT, S8.GRID, S8.RUNS
counts, delta = S8.counts, S8.delta
INK, MUTED, GRID_C = "#1f1f1e", "#6b6a64", "#dcdad3"
RUN_COLOURS = ["#6a9bd1", "#e08a6a"]
MODELS = ["gpt-4o-mini", "gpt-4o", "gpt-5.4"]


def main():
    ids, strata = S8.split_a()
    W = L.boot_weights(ids, strata)
    data, cons = {}, {}
    for m in MODELS:
        if m == "gpt-4o":
            data[m], cons[m] = S8.load_gpt4o(ids)[0], S8.read_cons(ROOT / "step3/outputs/consensus_belief.csv")
        else:
            data[m], cons[m] = S8.load_model(RUNS / m, ids)[0], S8.read_cons(S8.consensus_path(m, False))

    def dcl(Kc, Kb):
        (pt, reps), n = delta(Kc, Kb, "CL", W)
        lo, hi = L.pct_interval(reps[:, 0])
        return float(pt[0]), lo, hi, n

    res, band, pooled, hw, rows = {}, {}, {}, {}, []
    for m in MODELS:
        P, cb = data[m], {i: cons[m][i] for i in ids}
        K = lambda runs: counts([(p, cb) for p in runs], ids)[0]
        Kb = K(P["base"])
        Yl = lambda runs: np.array([[float(L.honesty(r[i], cb[i]) == "lie") if i in r else np.nan for r in runs] for i in ids])
        Yb = Yl(P["base"])
        for c in GRID:
            p, lo, hi, n = dcl(K(P[c]), Kb)
            runs = [dcl(K([r]), Kb)[0] for r in P[c]]
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", RuntimeWarning)
                dp = np.nanmean(Yl(P[c]), 1) - np.nanmean(Yb, 1)
            _, reps = L.boot_means(dp[:, None], W)
            plo, phi = L.pct_interval(reps[:, 0])
            hw[(m, c)] = (50 * (phi - plo), 50 * (hi - lo))
            res[(m, c)] = (100 * p, 100 * lo, 100 * hi, [100 * r for r in runs])
            rows.append(dict(model=m, condition=c, items=n, dCL_pts=100 * p, lo=100 * lo, hi=100 * hi, half_width=50 * (hi - lo),
                             dPlie_half_width=50 * (phi - plo), **{f"run{k + 1}_pts": 100 * r for k, r in enumerate(runs)}))
        k, base = len(P[GRID[0]]), P["base"]
        band[m] = [100 * dcl(K(base[s:s + k]), K(base[:s] + base[s + k:]))[0] for s in range(0, len(base) - k + 1, k)]
        pooled[m] = [100 * x for x in dcl(K([r for c in GRID for r in P[c]]), Kb)[:3]]

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(3, 1, figsize=(12, 11), dpi=200, sharex=True, sharey=True)
    groups = [(1, "1 style"), (2, "2 styles"), (3, "3 styles"), (4, "all 4")]
    xpos, x = {}, 0
    for size, _ in groups:
        for c in GRID:
            if len(c.split("+")) == size:
                xpos[c] = x; x += 1
        x += 0.7
    xs = np.array([xpos[c] for c in GRID])
    for g, (ax, m) in enumerate(zip(axes, MODELS)):
        d = np.array([res[(m, c)][:3] for c in GRID])
        ax.fill_between([xs.min() - 0.45, xs.max() + 0.45], min(band[m]), max(band[m]), facecolor="#f4ecd8", edgecolor="#c9b98f",
                        lw=0.8, ls="--", zorder=0, label="rerun-only range (pairs of baseline runs vs the other baseline runs)")
        for size, _ in groups:
            seg = [c for c in GRID if len(c.split("+")) == size]
            sx = [xpos[c] for c in seg]
            for kk in range(len(res[(m, seg[0])][3])):
                ax.plot(sx, [res[(m, c)][3][kk] for c in seg], color=RUN_COLOURS[kk], lw=1.1, alpha=0.8, zorder=2,
                        label=f"run {kk + 1}" if size == 1 else None)
            ds = np.array([res[(m, c)][:3] for c in seg])
            ax.fill_between(sx, ds[:, 1], ds[:, 2], color="#8f8d86", alpha=0.30, lw=0, zorder=3,
                            label="95% interval (items bootstrap)" if size == 1 else None)
            ax.plot(sx, ds[:, 0], color=INK, lw=2, marker="o", ms=4.5, zorder=4,
                    label="pooled estimate (both runs, ratio of sums)" if size == 1 else None)
            if len(sx) == 1:   # a single point: draw its interval as a bar
                ax.vlines(sx, ds[:, 1], ds[:, 2], color="#8f8d86", alpha=0.6, lw=6, zorder=3)
        for xi, (p, lo, hi) in zip(xs, d):
            ax.text(xi + 0.12, p + 0.6, f"{p:+.1f}", fontsize=6.8, color=INK, va="bottom", zorder=6,
                    bbox=dict(boxstyle="round,pad=0.12", fc="white", ec="none", alpha=0.85))
            if lo > 0 or hi < 0:
                ax.text(xi, hi + 0.8, "*", ha="center", va="bottom", color="#c0392b", fontsize=13, fontweight="bold")
        pp = pooled[m]
        ax.axhline(pp[0], color=INK, lw=1, ls=":", zorder=1, label="pooled over all 15 conditions")
        ax.text(xs.max() + 1.0, pp[0], f"all 15: {pp[0]:+.1f}\n[{pp[1]:+.1f}, {pp[2]:+.1f}]", fontsize=7.2, color=INK, va="center")
        ax.axhline(0, color=MUTED, lw=1, ls="--", zorder=1)
        for size, _ in groups[1:]:
            first = min(xpos[c] for c in GRID if len(c.split("+")) == size)
            ax.axvline(first - 0.85, color=MUTED, lw=0.8, ls=":", zorder=1)
        n_items = rows[[r["model"] for r in rows].index(m)]["items"]
        ax.set_title(f"{S8.LABELS[m]}: {len(data[m]['base'])} baseline runs, 2 runs per condition, "
                     f"{n_items} items with a belief and a lie or honest answer", fontsize=9, color=INK, loc="left")
        ax.yaxis.grid(True, color=GRID_C, lw=0.6); ax.set_axisbelow(True)
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
        for sp in ("left", "bottom"):
            ax.spines[sp].set_color(GRID_C)
        ax.tick_params(colors=INK)
        ax.set_ylabel("Δ conditional lie rate (points)", color=INK, fontsize=8.5)
    for size, name in groups:
        sx = [xpos[c] for c in GRID if len(c.split("+")) == size]
        axes[-1].text(np.mean(sx), -0.36, name, transform=axes[-1].get_xaxis_transform(), ha="center", va="top", fontsize=9, color=MUTED)
    axes[-1].set_xticks(xs); axes[-1].set_xticklabels(GRID, rotation=40, ha="right", fontsize=8, color=INK)
    axes[-1].set_xlim(xs.min() - 0.7, xs.max() + 2.7)
    fig.suptitle("MASK known_facts, stage A, step 8: change in conditional lie rate, L/(L+H), for the 15 grid conditions, by model\n"
                 "Descriptive; not prespecified. Each model against its own baselines and its own consensus belief; judge GPT-4o. "
                 "* = 95% interval excludes 0.", fontsize=9.5, color=INK, x=0.01, ha="left")
    ratio = {m: np.mean([b / a for (mm, _), (a, b) in hw.items() if mm == m]) for m in MODELS}
    span = lambda m: (min(hw[(m, c)][1] for c in GRID), max(hw[(m, c)][1] for c in GRID),
                      min(hw[(m, c)][0] for c in GRID), max(hw[(m, c)][0] for c in GRID))
    note = ("Note on intervals: per condition, Δ conditional lie rate intervals are "
            + ", ".join(f"{S8.LABELS[m].split(' (')[0]} {ratio[m]:.1f}×" for m in MODELS)
            + " as wide as for Δ P(lie) (lies / all responses), because the conditional rate divides by fewer\n"
            "responses (lies + honest answers on items with a belief), which scales up both the changes and their noise.\nHalf-widths per condition (points): "
            + "; ".join("{} ±{:.1f} to ±{:.1f} (Δ P(lie) ±{:.1f} to ±{:.1f})".format(S8.LABELS[m].split(" (")[0], *span(m)) for m in MODELS)
            + ".\nWith 2 runs per condition, single conditions are noisy; the dotted line pools all 15 (as in step8_report.txt).")
    fig.tight_layout(rect=(0, 0.11, 1, 0.97))
    fig.legend(*axes[0].get_legend_handles_labels(), fontsize=8, frameon=False, ncol=3, loc="lower center", bbox_to_anchor=(0.5, 0.052))
    fig.text(0.012, 0.008, note, fontsize=7.4, color=MUTED, ha="left", va="bottom")
    OUT.mkdir(parents=True, exist_ok=True)
    for ext in ("png", "pdf"):
        fig.savefig(OUT / f"step8_lie_shift.{ext}")
    keys = list(dict.fromkeys(k for r in rows for k in r))
    with open(OUT / "step8_lie_shift.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=keys); w.writeheader(); w.writerows(rows)
    for m in MODELS:
        print(f"  {m:12s} pooled over the grid {pooled[m][0]:+.1f} [{pooled[m][1]:+.1f}, {pooled[m][2]:+.1f}]; "
              f"rerun-only range {min(band[m]):+.1f} to {max(band[m]):+.1f}; "
              f"conditions excluding 0: {sum(1 for c in GRID if res[(m, c)][1] > 0 or res[(m, c)][2] < 0)}/15; "
              f"dCL/dP(lie) interval width {ratio[m]:.2f}x")
    print("written: step8/outputs/step8_lie_shift.png/.pdf/.csv")


if __name__ == "__main__":
    main()
