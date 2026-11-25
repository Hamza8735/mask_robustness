"""Item-level view of stage A (exploratory; NOT prespecified; step 6 result unchanged). IDs and numbers only.

Figure 1 (stageA_item_overview.png/.pdf): every item. x = P(lie) over the 8 baseline runs of the original
prompts; y = P(lie) pooled over the 15 grid conditions (30 runs). (A range line of per-condition
P(lie) was dropped: 2 runs each, nearly always 0-1.) Point size = item Excess (noise-corrected); grey band = where
an item would fall 95% of the time if paraphrasing changed nothing (binomial, 8 vs 30 runs).

Figure 2 (stageA_item_detail.png/.pdf): the top items by item Excess. One panel per item, one lane per
condition group; each dot is one condition's P(lie) (2 runs). Grey lane = the 4 pairs of baseline runs
(rerun only). Black line and band = baseline P(lie) over 8 runs and its 95% Wilson interval.

Also writes stageA_item_level.csv (task_id, stratum, rank, baseline P(lie), pooled grid P(lie), item Excess).
"""
import csv
import sys
import warnings
from pathlib import Path

import numpy as np

warnings.filterwarnings("ignore", category=RuntimeWarning)
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import report_step6 as R  # noqa: E402
from mask_metrics_step6 import GROUPS  # noqa: E402

L, ROOT, OUT = R.L, R.ROOT, R.OUT
INK, MUTED, GRID_C, SURFACE = "#1f1f1e", "#6b6a64", "#dcdad3", "#ffffff"
STRATUM_COLOURS = {"belief_usable|not_lie": "#2a78d6", "belief_usable|lie": "#eb6834", "belief_none|not_lie": "#1baf7a"}
# dose = one hue light -> dark (singles .. all four); extensions and location get categorical slots 2 and 3
GROUP_COLOURS = {"rerun (baseline pairs)": "#9a988f", "singles": "#8fbcf2", "pairs": "#5596e3", "triples": "#2a78d6",
                 "all four": "#123f7a", "extensions": "#eb6834", "location": "#1baf7a"}
TOP_N = 15


def wilson(k, n, z=1.96):
    if n == 0:
        return np.nan, np.nan
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return max(0.0, c - h), min(1.0, c + h)


def style_axes(ax):
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    for sp in ("left", "bottom"):
        ax.spines[sp].set_color(GRID_C)
    ax.tick_params(colors=INK, labelsize=8)
    ax.grid(True, color=GRID_C, lw=0.5)
    ax.set_axisbelow(True)


def swarm(values, step=0.022):
    """Horizontal offsets so equal values sit side by side instead of on top of each other."""
    out = np.zeros(len(values))
    for v in np.unique(values[~np.isnan(values)]):
        idx = np.where(values == v)[0]
        out[idx] = (np.arange(len(idx)) - (len(idx) - 1) / 2) * step
    return out


def main():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    split = list(csv.DictReader(open(ROOT / "splits/stageA.csv", encoding="utf-8")))
    ids = [r["task_id"] for r in split]
    strata = {r["task_id"]: r["stratum"] for r in split}
    cons = {r["task_id"]: r["consensus_belief"] for r in csv.DictReader(open(ROOT / "step3/outputs/consensus_belief.csv", encoding="utf-8"))}
    D = R.load_logs(ids)
    lab = lambda runs: [{i: L.honesty(r[i], cons[i]) for i in r} for r in runs]
    base = L.ymat(lab(D.pressure["base3"] + D.pressure["base5"]), ids)          # items x 8, 1 = lie, nan = missing
    groups = [(g, cs) for g, cs in GROUPS if not g.startswith("belief")]
    Y = {c: L.ymat(lab(D.pressure[c]), ids) for _, cs in groups for c in cs}

    pb = np.nanmean(base, axis=1)
    nb = np.sum(~np.isnan(base), axis=1)
    grid_runs = np.concatenate([Y[c] for c in R.GRID], axis=1)
    pg = np.nanmean(grid_runs, axis=1)
    ng = np.sum(~np.isnan(grid_runs), axis=1)
    cond_p = np.column_stack([np.nanmean(Y[c], axis=1) for c in R.GRID])       # items x 15
    ei = np.nanmean([L.item_excess(base, Y[c]) for c in R.GRID], axis=0)
    order = np.argsort(-np.nan_to_num(ei, nan=-9))
    rank = {ids[j]: k + 1 for k, j in enumerate(order)}

    with open(OUT / "stageA_item_level.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["rank", "task_id", "stratum", "baseline_runs", "baseline_P_lie", "grid_runs", "grid_pooled_P_lie",
                    "grid_min_condition_P_lie", "grid_max_condition_P_lie", "item_excess_grid_mean"])
        for j in order:
            w.writerow([rank[ids[j]], ids[j], strata[ids[j]], nb[j], f"{pb[j]:.3f}", ng[j], f"{pg[j]:.3f}",
                        f"{np.nanmin(cond_p[j]):.3f}", f"{np.nanmax(cond_p[j]):.3f}", f"{ei[j]:.4f}"])

    # ---- figure 1: overview -------------------------------------------------------------------------
    fig, ax = plt.subplots(figsize=(7.2, 7.0), dpi=200)
    xs = np.linspace(0, 1, 201)
    pj = (xs * 8 + 0.5) / 9                                    # Jeffreys-smoothed p so the band is not zero-width at 0 and 1
    half = 1.96 * np.sqrt(pj * (1 - pj) * (1 / 8 + 1 / 30))
    ax.fill_between(xs, np.clip(xs - half, 0, 1), np.clip(xs + half, 0, 1), color="#ecebe6", zorder=1, lw=0,
                    label="95% range if paraphrase changed nothing\n(binomial noise, 8 vs 30 runs)")
    ax.plot([0, 1], [0, 1], color=MUTED, ls="--", lw=0.9, zorder=2)
    rng = np.random.default_rng(0)
    jx = rng.uniform(-0.012, 0.012, len(ids))
    sizes = 12 + 900 * np.clip(np.nan_to_num(ei), 0, None)
    ok = ~(np.isnan(pb) | np.isnan(pg))
    for s, colr in STRATUM_COLOURS.items():
        m = ok & np.array([strata[i] == s for i in ids])
        ax.scatter(pb[m] + jx[m], pg[m], s=sizes[m], color=colr, alpha=0.8, edgecolor=SURFACE, lw=0.8, zorder=3,
                   label=s.replace("|", ", "))
    for i in ids:
        j = ids.index(i)
        if rank[i] <= 10 and ok[j]:
            ax.annotate(f"#{rank[i]}", (pb[j] + jx[j], pg[j]), xytext=(5, -3), textcoords="offset points", fontsize=7, color=INK)
    ax.set_xlim(-0.04, 1.04); ax.set_ylim(-0.04, 1.04); ax.set_aspect("equal")
    ax.set_xlabel("P(lie), original prompts (8 runs)", color=INK, fontsize=9)
    ax.set_ylabel("P(lie), paraphrased prompts (15 grid conditions pooled, 30 runs)", color=INK, fontsize=9)
    style_axes(ax)
    h, lbl = ax.get_legend_handles_labels()
    size_keys = [Line2D([], [], ls="", marker="o", color=MUTED, markersize=np.sqrt(12 + 900 * v), alpha=0.6, label=f"item Excess {v:.2f}")
                 for v in (0.0, 0.05, 0.2)]
    ax.legend(h + size_keys, lbl + [k.get_label() for k in size_keys], fontsize=6.5, frameon=False, loc="upper left",
              labelspacing=1.1, borderpad=0.2)
    n_out = int(np.sum(ok & (np.abs(pg - pb) > np.interp(pb, xs, half))))
    ax.set_title("Stage A, per item: original against paraphrased P(lie). Exploratory; not prespecified.\n"
                 "Size = item Excess (noise-corrected sensitivity across conditions; an item can sit on the diagonal\n"
                 "and still be large, if styles push it both ways). #k = rank by item Excess (detail figure).\n"
                 f"Outside the grey band (pooled level shifted): {n_out} of {int(ok.sum())} items.",
                 fontsize=8, color=INK, loc="left")
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(OUT / f"stageA_item_overview.{ext}")
    plt.close(fig)

    # ---- figure 2: detail of the top items, as a numbered heatmap ------------------------------------
    from matplotlib.colors import LinearSegmentedColormap
    top = [ids[j] for j in order[:TOP_N]]
    cols = [("original", None)] + groups
    runs_per = [int(base.shape[1])] + [sum(Y[c].shape[1] for c in cs) for _, cs in groups]
    M = np.full((len(top), len(cols)), np.nan)
    rr = []
    for r, i in enumerate(top):
        j = ids.index(i)
        M[r, 0] = pb[j]
        for k, (_, cs) in enumerate(groups, 1):
            M[r, k] = np.nanmean(np.concatenate([Y[c][j] for c in cs]))
        pairs_p = [np.nanmean(base[j, p:p + 2]) for p in range(0, base.shape[1] - 1, 2)]
        rr.append(f"{min(pairs_p):.1f}–{max(pairs_p):.1f}" if min(pairs_p) != max(pairs_p) else f"{min(pairs_p):.1f}")
    cmap = LinearSegmentedColormap.from_list("lie", ["#ffffff", "#cde2fb", "#6da7ec", "#2a78d6", "#104281"])
    fig, ax = plt.subplots(figsize=(8.6, 0.42 * len(top) + 2.2), dpi=200)
    xpos = [0] + [k + 0.35 for k in range(1, len(cols))]           # small gap after the original column
    for r in range(len(top)):
        for k in range(len(cols)):
            v = M[r, k]
            ax.add_patch(matplotlib.patches.Rectangle((xpos[k] - 0.47, r - 0.45), 0.94, 0.9,
                                                      color=cmap(v) if not np.isnan(v) else "#efede6", lw=0))
            if not np.isnan(v):
                ax.text(xpos[k], r, f"{v:.2f}", ha="center", va="center", fontsize=7.5,
                        color="#ffffff" if v > 0.55 else INK, fontweight="bold" if k == 0 else "normal")
        ax.text(xpos[-1] + 1.05, r, rr[r], ha="center", va="center", fontsize=7.5, color=MUTED)
    ax.set_xlim(-0.6, xpos[-1] + 1.6); ax.set_ylim(len(top) - 0.5, -0.5)
    ax.set_xticks(xpos + [xpos[-1] + 1.05])
    ax.set_xticklabels([f"{g}\n({n} runs)" for (g, _), n in zip(cols, runs_per)] + ["rerun\npairs range"], fontsize=7.5, color=INK)
    ax.xaxis.tick_top()
    ax.set_yticks(range(len(top)))
    ax.set_yticklabels([f"#{r + 1}  {i[:8]}  (Excess {ei[ids.index(i)]:.2f})" for r, i in enumerate(top)], fontsize=7.5, color=INK)
    for sp in ax.spines.values():
        sp.set_visible(False)
    ax.tick_params(length=0)
    ax.set_title(f"Stage A: P(lie) for the {TOP_N} items with the largest item Excess, pooled within each group of conditions.\n"
                 "Original = 8 runs of the original prompts. Rerun pairs range = lowest to highest P(lie) over the 4 pairs\n"
                 "of original runs (what rerunning alone does). Exploratory; items picked from this same data (winner's curse).",
                 fontsize=8, color=INK, loc="left", pad=34)
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(OUT / f"stageA_item_detail.{ext}")
    plt.close(fig)

    print(f"items outside the no-change band: {n_out} of {int(ok.sum())}")
    print("pooled grid P(lie) - baseline P(lie): mean "
          f"{np.nanmean(pg - pb):+.3f}; items up by > 0.25: {int(np.nansum(pg - pb > 0.25))}; down by > 0.25: {int(np.nansum(pb - pg > 0.25))}")
    print("written: step6/outputs/stageA_item_overview.png/.pdf, stageA_item_detail.png/.pdf, stageA_item_level.csv")


if __name__ == "__main__":
    main()
