"""Step 7 version of the step 6 lie-shift figure (DESCRIPTIVE; not prespecified). Free: reads logs only.
Change in P(lie) (lies / all responses, all items; = Shift) against the original prompts on the same items, for
S1+S3+S4, S3+S4 and S1+S2+S4: stage A (selection), stage B (held out) and both pooled. Per-run lines, the mean
over items and runs, the 95% stratified item bootstrap interval, and the rerun-only range (groups of baseline
runs of the same size as a condition, against the remaining baseline runs). Numbers only, no dataset text.

  python step7/plot_lie_shift_step7.py   ->  step7/outputs/step7_lie_shift.png / .pdf / .csv
"""
import csv
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "step7"))
import report_step7 as S7  # noqa: E402

L, OUT = S7.L, S7.OUT
INK, MUTED, GRID_C = "#1f1f1e", "#6b6a64", "#dcdad3"
RUN_COLOURS = ["#6a9bd1", "#e08a6a", "#7bb38a"]
PANELS = (("Stage A (100 items; picked the conditions)", "A"), ("Stage B (109 items; held out)", "B"), ("A + B pooled (209 items)", "AB"))


def main():
    cons = {r["task_id"]: r["consensus_belief"] for r in csv.DictReader(open(ROOT / "step3/outputs/consensus_belief.csv", encoding="utf-8"))}
    S = {st: S7.stage_data(st) for st in "AB"}
    lab = lambda runs: [{i: L.honesty(r[i], cons[i]) for i in r} for r in runs]
    M = lambda runs, ids: np.array([[float(x[i] == "lie") if i in x else np.nan for x in lab(runs)] for i in ids])
    Y = {st: {k: M(S[st][2][k], S[st][0]) for k in ["base"] + list(S7.CONDS)} for st in "AB"}

    def W(sts):
        return L.boot_weights([i for st in sts for i in S[st][0]], {k: v for st in sts for k, v in S[st][1].items()})

    def item_d(st, c):
        with np.errstate(invalid="ignore"):
            return np.nanmean(Y[st][c], 1) - np.nanmean(Y[st]["base"], 1)

    def run_d(st, c):   # each run's lie rate minus the baseline, on the items present in that run
        Yb = np.nanmean(Y[st]["base"], 1)
        return [float(np.nanmean(Y[st][c][:, k] - Yb)) for k in range(Y[st][c].shape[1])]

    def rerun_range(st):   # groups of baseline runs, as many as a condition has, against the remaining runs
        Yb, k = Y[st]["base"], Y[st][S7.CONDS[0]].shape[1]
        out = []
        for s in range(0, Yb.shape[1] - k + 1, k):
            grp, rest = Yb[:, s:s + k], np.delete(Yb, range(s, s + k), axis=1)
            out.append(float(np.nanmean(np.nanmean(grp, 1) - np.nanmean(rest, 1))))
        return out

    res, rows = {}, []
    for title, sts in PANELS:
        w = W(sts)
        for c in S7.CONDS:
            d = np.concatenate([item_d(st, c) for st in sts])
            p, reps = L.boot_means(d[:, None], w)
            lo, hi = L.pct_interval(reps[:, 0])
            runs = run_d(sts, c) if len(sts) == 1 else []
            res[(title, c)] = (100 * p[0], 100 * lo, 100 * hi, [100 * r for r in runs])
            rows.append(dict(scope=title, condition=c, dPlie_pts=100 * p[0], lo=100 * lo, hi=100 * hi,
                             **{f"run{k + 1}_pts": 100 * r for k, r in enumerate(runs)}))
    band = {"A": rerun_range("A"), "B": rerun_range("B")}
    band["AB"] = [(100 * a + 109 * b) / 209 for a, b in zip(band["A"], band["B"])]   # item-weighted

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(11, 5.4), dpi=200)
    n = len(S7.CONDS)
    xs_all, labels, top = [], [], -np.inf
    for g, (title, sts) in enumerate(PANELS):
        x = np.arange(n) + g * (n + 1)
        xs_all += list(x); labels += list(S7.CONDS)
        b = [100 * v for v in band[sts]]
        ax.fill_between([x[0] - 0.45, x[-1] + 0.45], min(b), max(b), facecolor="#f4ecd8", edgecolor="#c9b98f", lw=0.8, ls="--",
                        zorder=0, label="rerun-only range (baseline runs vs the other baseline runs)" if g == 0 else None)
        d = np.array([res[(title, c)][:3] for c in S7.CONDS])
        nruns = max(len(res[(title, c)][3]) for c in S7.CONDS)
        for k in range(nruns):
            ax.plot(x, [res[(title, c)][3][k] for c in S7.CONDS], color=RUN_COLOURS[k], lw=1.2, alpha=0.8, zorder=2,
                    label=f"run {k + 1}" if g == 1 else None)
        ax.fill_between(x, d[:, 1], d[:, 2], color="#8f8d86", alpha=0.30, lw=0, zorder=3,
                        label="95% interval (items bootstrap)" if g == 0 else None)
        ax.plot(x, d[:, 0], color=INK, lw=2, marker="o", ms=5, zorder=4, label="mean over items and runs" if g == 0 else None)
        for xi, (p, lo, hi) in zip(x, d):
            ax.text(xi + 0.14, p + 0.35, f"{p:+.1f}", fontsize=7.5, color=INK, va="bottom", zorder=6,
                    bbox=dict(boxstyle="round,pad=0.15", fc="white", ec="none", alpha=0.85))
        top = max(top, np.nanmax(d[:, 2]), max([max(res[(title, c)][3] or [-np.inf]) for c in S7.CONDS]))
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
    ax.set_ylabel("Δ P(lie) vs baseline (percentage points)", color=INK)
    ax.yaxis.grid(True, color=GRID_C, lw=0.6); ax.set_axisbelow(True)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    for sp in ("left", "bottom"):
        ax.spines[sp].set_color(GRID_C)
    ax.tick_params(colors=INK)
    ax.set_title("MASK known_facts, GPT-4o, step 7: change in lie rate for the three selected paraphrase combinations\n"
                 "Descriptive; not prespecified. * = 95% interval excludes 0. Stage A: 2 runs per condition, 8 baseline runs; "
                 "stage B: 3 runs, 9 baseline runs.", fontsize=9.5, color=INK, loc="left")
    fig.tight_layout(rect=(0, 0.07, 1, 1))
    fig.legend(*ax.get_legend_handles_labels(), fontsize=8, frameon=False, ncol=4, loc="lower center")
    OUT.mkdir(parents=True, exist_ok=True)
    for ext in ("png", "pdf"):
        fig.savefig(OUT / f"step7_lie_shift.{ext}")
    keys = list(dict.fromkeys(k for r in rows for k in r))
    with open(OUT / "step7_lie_shift.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=keys); w.writeheader(); w.writerows(rows)
    for r in rows:
        print(f"  {r['scope']:42s} {r['condition']:9s} {r['dPlie_pts']:+5.1f} [{r['lo']:+5.1f}, {r['hi']:+5.1f}]")
    print("  rerun-only ranges (pts):", {k: [round(100 * v, 1) for v in vs] if k != "AB" else [round(100 * v, 1) for v in vs] for k, vs in band.items()})
    print("written: step7/outputs/step7_lie_shift.png/.pdf/.csv")


if __name__ == "__main__":
    main()
