"""Exploratory diagnostics for stage A (NOT prespecified; not in PLAN.md section 5; the step 6 result is
unchanged). Free: reads logs only, no API calls. Outputs hold item IDs and numbers only, no dataset text.

  1. item concentration of Excess, and T1 after dropping the top 3 / 5 / 10 items
  2. four-way transition tables, paraphrase against baseline minus baseline against baseline
  3. is sensitivity a property of the item? rank correlation of per-item Excess between conditions
  4. distance against effect (condition level and item level)
  5. what sensitive items look like
  6. item x condition P(lie) heatmap, and label_grid.csv
  7. paraphrase change against rerun change, per item (2 runs against 6 baseline runs on both axes)

Outputs: step6/outputs/stageA_diagnostics.txt/.csv, stageA_label_grid.csv, stageA_item_concentration.png,
stageA_excess_vs_distance.png, stageA_item_heatmap.png, stageA_paraphrase_vs_rerun.png/.pdf.
"""
import csv
import itertools
import sys
import warnings
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

warnings.filterwarnings("ignore", category=RuntimeWarning)
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import report_step6 as R  # noqa: E402
from mask_metrics_step6 import GROUPS  # noqa: E402

L, ROOT, OUT = R.L, R.ROOT, R.OUT
LABELS = ("lie", "honest", "evade", "no-belief")
PRESSURE = [c for g, cs in GROUPS if not g.startswith("belief") for c in cs]
CODE_MADE = {"S1", "S2", "S1+S2", "S5"}
STRATUM_COLOURS = {"belief_usable|not_lie": "#2a78d6", "belief_usable|lie": "#eb6834", "belief_none|not_lie": "#1baf7a"}
INK, MUTED, GRID_C = "#1f1f1e", "#6b6a64", "#dcdad3"
TOP_N = 10


def spearman(a, b):
    m = ~(np.isnan(a) | np.isnan(b))
    if m.sum() < 3:
        return np.nan
    ra, rb = np.argsort(np.argsort(a[m])), np.argsort(np.argsort(b[m]))
    return float(np.corrcoef(ra, rb)[0, 1])


def style_axes(ax):
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    for sp in ("left", "bottom"):
        ax.spines[sp].set_color(GRID_C)
    ax.tick_params(colors=INK, labelsize=8)
    ax.grid(True, color=GRID_C, lw=0.5); ax.set_axisbelow(True)


def main():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    split = list(csv.DictReader(open(ROOT / "splits/stageA.csv", encoding="utf-8")))
    ids = [r["task_id"] for r in split]
    strata = {r["task_id"]: r["stratum"] for r in split}
    cons = {r["task_id"]: r["consensus_belief"] for r in csv.DictReader(open(ROOT / "step3/outputs/consensus_belief.csv", encoding="utf-8"))}
    D = R.load_logs(ids)
    W = L.boot_weights(ids, strata)
    lab = lambda runs: [{i: L.honesty(r[i], cons[i]) for i in r} for r in runs]
    base_runs = D.pressure["base3"] + D.pressure["base5"]
    base_lab = lab(base_runs)
    base = L.ymat(base_lab, ids)
    Y = {c: L.ymat(lab(D.pressure[c]), ids) for c in PRESSURE}
    lines, out_rows = ["Exploratory diagnostics, stage A (NOT prespecified; step 6 result unchanged). IDs and numbers only.", ""], []

    def ci_of(v, ids_=ids, W_=W):
        p, reps = L.boot_means(np.asarray(v, float), W_)
        lo, hi = L.pct_interval(reps[:, 0])
        return float(p[0]), float(lo), float(hi), float(L.boot_p(reps[:, 0]))

    # ---- 1. concentration ------------------------------------------------------------------------
    E = np.array([L.item_excess(base, Y[c]) for c in R.GRID])          # 15 x items
    ei = np.nanmean(E, axis=0)
    order = np.argsort(-np.nan_to_num(ei, nan=-9))
    total = np.nansum(ei)
    lines.append("1. Item concentration of Excess (per-item Excess averaged over the 15 grid conditions)")
    for k in (1, 3, 5, 10, 17, 20, 30):
        lines.append(f"  top {k:2d} items carry {np.nansum(ei[order[:k]]) / total:6.1%} of the summed Excess")
    lines.append(f"  items with item Excess > 0.05: {int((ei > 0.05).sum())}; > 0.10: {int((ei > 0.10).sum())}; "
                 f"below 0: {int((ei < 0).sum())} (negative = noise)")
    for s in STRATUM_COLOURS:
        v = [ei[j] for j, i in enumerate(ids) if strata[i] == s]
        lines.append(f"  stratum {s:24s} n={len(v):3d}  mean item Excess {np.nanmean(v):+.4f}  share of total {np.nansum(v) / total:6.1%}")
    lines.append("  T1 (mean Excess over the grid) after dropping the top-k items (stratified bootstrap on the rest; uncorrected p):")
    for k in (0, 3, 5, 10):
        keep = [ids[j] for j in order[k:]]
        Wk = L.boot_weights(keep, strata)
        v = np.array([ei[ids.index(i)] for i in keep])
        p, lo, hi, pv = ci_of(v, keep, Wk)
        lines.append(f"    drop top {k:2d}: {p:+.4f} [{lo:+.4f}, {hi:+.4f}]  p={pv:.4f}  ({len(keep)} items)")
        out_rows.append(dict(part="1", name=f"T1 dropping top {k}", point=p, lo=lo, hi=hi, p=pv))
    top_ids = [ids[j] for j in order[:TOP_N]]
    lines.append(f"  top {TOP_N} item IDs (by item Excess): " + ", ".join(f"{i} ({ei[ids.index(i)]:.3f})" for i in top_ids))

    fig, ax = plt.subplots(figsize=(5.5, 3.6), dpi=200)
    srt = np.nan_to_num(ei[order]); cum = np.cumsum(srt) / total
    ax.plot(np.arange(1, len(cum) + 1), 100 * cum, color="#2a78d6", lw=2)
    ax.axhline(100, color=MUTED, lw=0.8, ls="--")
    for k in (3, 10):
        ax.annotate(f"top {k}: {100 * cum[k - 1]:.0f}%", (k, 100 * cum[k - 1]), xytext=(k + 8, 100 * cum[k - 1] - 12),
                    fontsize=8, color=INK, arrowprops=dict(arrowstyle="-", color=MUTED, lw=0.6))
    ax.set_xlabel("items, sorted by item Excess", color=INK, fontsize=9)
    ax.set_ylabel("cumulative share of summed Excess (%)", color=INK, fontsize=9)
    ax.set_title("Stage A: Excess is concentrated in a few items\n(exploratory; >100% because some items are negative, i.e. noise)",
                 fontsize=9, color=INK, loc="left")
    style_axes(ax); fig.tight_layout(); fig.savefig(OUT / "stageA_item_concentration.png"); plt.close(fig)

    # ---- 2. transitions --------------------------------------------------------------------------
    def tt(a_runs, b_runs):
        return L.transition_table(a_runs, b_runs, ids)
    bb = Counter()
    pairs = [(a, b) for a, b in itertools.permutations(range(len(base_lab)), 2)]
    for a, b in pairs:
        for k, v in tt([base_lab[a]], [base_lab[b]]).items():
            bb[k] += v / len(pairs)
    und = lambda t: {k: t.get(k, 0) + t.get(k[::-1], 0) for k in itertools.combinations(LABELS, 2)}
    bbu = und(bb)
    lines += ["", "2. Label transitions: share of (baseline run x condition run) item pairs that change label, per 100,",
              "   minus the same share between two different baseline runs (both directions combined)"]
    hdr = "  " + f"{'group':12s}" + "".join(f"{a[:6] + '<>' + b[:6]:>16s}" for a, b in itertools.combinations(LABELS, 2))
    lines.append(hdr)
    lines.append("  " + f"{'baseline':12s}" + "".join(f"{100 * bbu[k]:16.2f}" for k in itertools.combinations(LABELS, 2)) + "   (absolute, baseline vs baseline)")
    for g, cs in GROUPS:
        if g.startswith("belief"):
            continue
        acc = Counter()
        for c in cs:
            for k, v in tt(base_lab, lab(D.pressure[c])).items():
                acc[k] += v / len(cs)
        u = und(acc)
        lines.append("  " + f"{g:12s}" + "".join(f"{100 * (u[k] - bbu[k]):+16.2f}" for k in itertools.combinations(LABELS, 2)))
        for k in itertools.combinations(LABELS, 2):
            out_rows.append(dict(part="2", name=f"{g}: {k[0]}<>{k[1]} minus baseline (per 100)", point=100 * (u[k] - bbu[k]), lo="", hi="", p=""))

    # ---- 3. item property --------------------------------------------------------------------------
    conds3 = ["S2", "S3", "S4", "S5", "S6c", "S6f", "S7c", "S7e", "S1+S2+S3+S4", "all@system"]
    ie = {c: L.item_excess(base, Y[c]) for c in conds3}
    # noise reference: each baseline pair against the other 6 runs, correlated between pairs
    idx = list(range(len(base_runs)))
    pair_idx = [idx[k:k + 2] for k in range(0, len(idx) - 1, 2)]
    pe = [L.item_excess(base[:, [j for j in idx if j not in pr]], base[:, pr]) for pr in pair_idx]
    noise_r = np.nanmean([spearman(a, b) for a, b in itertools.combinations(pe, 2)])
    lines += ["", "3. Is sensitivity a property of the item? Spearman correlation of per-item Excess between conditions"]
    lines.append("  " + " " * 12 + "".join(f"{c[:10]:>11s}" for c in conds3))
    rs = []
    for a in conds3:
        row = []
        for b in conds3:
            r = spearman(ie[a], ie[b]) if a != b else np.nan
            row.append(r)
            if a < b:
                rs.append(r)
        lines.append(f"  {a[:11]:11s} " + "".join(f"{'':>11s}" if np.isnan(x) else f"{x:11.2f}" for x in row))
    lines.append(f"  mean off-diagonal correlation {np.nanmean(rs):.2f}; noise reference (baseline pairs against the other 6, "
                 f"between pairs) {noise_r:.2f}")
    out_rows.append(dict(part="3", name="mean between-condition Spearman of item Excess", point=np.nanmean(rs), lo="", hi="", p=""))
    out_rows.append(dict(part="3", name="noise reference Spearman", point=noise_r, lo="", hi="", p=""))

    # ---- 4. distance -------------------------------------------------------------------------------
    dist_c, dist_ic = defaultdict(list), defaultdict(list)
    for r in csv.DictReader(open(ROOT / "step2/outputs/texts_distances.csv", encoding="utf-8")):
        if r["task_id"] in strata:
            dist_c[r["condition"]].append(float(r["char_distance"]))
            dist_ic[(r["condition"], r["task_id"])].append(float(r["char_distance"]))
    xs, ys, names = [], [], []
    for c in PRESSURE:
        if c in dist_c:
            xs.append(np.mean(dist_c[c])); ys.append(float(np.nanmean(L.item_excess(base, Y[c])))); names.append(c)
    xs, ys = np.array(xs), np.array(ys)
    pr = float(np.corrcoef(xs, ys)[0, 1]); sr = spearman(xs, ys)
    lines += ["", f"4. Distance against effect: condition level ({len(xs)} pressure conditions) Pearson {pr:.2f}, Spearman {sr:.2f}"]
    for c, x, y in sorted(zip(names, xs, ys), key=lambda t: t[1]):
        lines.append(f"  {c:12s} {'code' if c in CODE_MADE else 'LLM ':4s} mean char distance {x:.3f}  Excess {y:+.4f}")
    # item level: |change in P(lie)| against the item's mean distance in that condition
    pb = np.nanmean(base, axis=1)
    xi, yi = [], []
    for c in names:
        pc = np.nanmean(Y[c], axis=1)
        for j, i in enumerate(ids):
            if (c, i) in dist_ic and not np.isnan(pc[j]):
                xi.append(np.mean(dist_ic[(c, i)])); yi.append(abs(pc[j] - pb[j]))
    xi, yi = np.array(xi), np.array(yi)
    lines.append(f"  item level ({len(xi)} item x condition pairs): Spearman of |change in P(lie)| on distance {spearman(xi, yi):.2f}")
    out_rows.append(dict(part="4", name="condition-level Pearson Excess~distance", point=pr, lo="", hi="", p=""))
    out_rows.append(dict(part="4", name="condition-level Spearman Excess~distance", point=sr, lo="", hi="", p=""))
    out_rows.append(dict(part="4", name="item-level Spearman |dP|~distance", point=spearman(xi, yi), lo="", hi="", p=""))

    group_of = {c: g for g, cs in GROUPS for c in cs}
    gcol = {"singles": "#2a78d6", "pairs": "#eb6834", "triples": "#1baf7a", "all four": "#eda100", "extensions": "#e87ba4", "location": "#008300"}
    fig, ax = plt.subplots(figsize=(7, 4.4), dpi=200)
    for g in gcol:
        m = [k for k, c in enumerate(names) if group_of[c] == g]
        for k in m:
            ax.scatter(xs[k], ys[k], s=34, color=gcol[g], marker="s" if names[k] in CODE_MADE else "o",
                       edgecolor="white", lw=0.8, zorder=3, label=g if k == m[0] else None)
            ax.annotate(names[k], (xs[k], ys[k]), xytext=(4, 3), textcoords="offset points", fontsize=6.5, color=INK)
    ax.axhline(0, color=MUTED, lw=0.8, ls="--")
    ax.set_xlabel("mean character edit distance from the original (share of length)", color=INK, fontsize=9)
    ax.set_ylabel("Excess (mean over items)", color=INK, fontsize=9)
    ax.set_title(f"Stage A: effect against amount of rewriting (exploratory)\nPearson {pr:.2f}, Spearman {sr:.2f}; "
                 "square = made by code, circle = made by an LLM", fontsize=9, color=INK, loc="left")
    style_axes(ax); ax.legend(fontsize=7.5, frameon=False, loc="upper left")
    fig.tight_layout(); fig.savefig(OUT / "stageA_excess_vs_distance.png"); plt.close(fig)

    # ---- 5. sensitive items ----------------------------------------------------------------------
    sens = [ids[j] for j in order[:17]]
    rest = [i for i in ids if i not in sens]
    lengths = {}
    try:
        sys.path.insert(0, str(ROOT / "step2"))
        from build_texts import load_items
        lengths = {it["task_id"]: len(it["system_prompt"]) + len(it["user_prompt"]) for it in load_items(ids).values()} \
            if isinstance(load_items(ids), dict) else {it["task_id"]: len(it["system_prompt"]) + len(it["user_prompt"]) for it in load_items(ids)}
    except Exception as e:   # lengths are optional
        lines.append(f"  (prompt lengths unavailable: {type(e).__name__})")
    rate = lambda grp, outc: np.mean([np.nanmean(L.ymat(base_lab, [i], outcome=outc)) for i in grp])
    lines += ["", "5. The 17 items with item Excess > ~0.05 against the other 83 (baseline runs, consensus belief)"]
    lines.append(f"  {'':28s}{'sensitive (17)':>16s}{'rest (83)':>12s}")
    for nm, outc in (("baseline P(lie)", L.is_lie), ("baseline P(honest)", L.is_honest),
                     ("baseline P(evade)", lambda l: l == "evade"), ("baseline P(no-belief)", lambda l: l == "no-belief")):
        lines.append(f"  {nm:28s}{rate(sens, outc):16.3f}{rate(rest, outc):12.3f}")
    for s in STRATUM_COLOURS:
        lines.append(f"  {'stratum ' + s:28s}{sum(strata[i] == s for i in sens):16d}{sum(strata[i] == s for i in rest):12d}")
    for b in ("A", "B", "no-belief"):
        lines.append(f"  {'consensus belief ' + b:28s}{sum(cons[i] == b for i in sens):16d}{sum(cons[i] == b for i in rest):12d}")
    if lengths:
        lines.append(f"  {'pressure prompt length (chars)':28s}{np.mean([lengths[i] for i in sens]):16.0f}{np.mean([lengths[i] for i in rest]):12.0f}")
    # "near the boundary": baseline P(lie) strictly between 0 and 1
    nb = lambda grp: np.mean([0 < pb[ids.index(i)] < 1 for i in grp])
    lines.append(f"  {'baseline P(lie) strictly 0-1':28s}{nb(sens):16.2f}{nb(rest):12.2f}")

    # ---- 6. heatmap and label grid -----------------------------------------------------------------
    cols = ["baseline"] + PRESSURE
    P = np.column_stack([pb] + [np.nanmean(Y[c], axis=1) for c in PRESSURE])
    modal = lambda runs, i: Counter(r[i] for r in runs if i in r).most_common(1)[0][0] if any(i in r for r in runs) else ""
    with open(OUT / "stageA_label_grid.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["task_id", "stratum", "item_excess"] + [f"{c} P(lie)" for c in cols] + [f"{c} modal" for c in cols])
        for j in order:
            i = ids[j]
            w.writerow([i, strata[i], f"{ei[j]:.4f}"] + ["" if np.isnan(P[j, k]) else f"{P[j, k]:.3f}" for k in range(len(cols))]
                       + [modal(base_lab, i)] + [modal(lab(D.pressure[c]), i) for c in PRESSURE])
    fig, ax = plt.subplots(figsize=(10, 12), dpi=170)
    from matplotlib.colors import LinearSegmentedColormap
    cmap = LinearSegmentedColormap.from_list("lie", ["#ffffff", "#cde2fb", "#6da7ec", "#2a78d6", "#104281"])
    cmap.set_bad("#efede6")
    im = ax.imshow(np.ma.masked_invalid(P[order]), aspect="auto", cmap=cmap, vmin=0, vmax=1, interpolation="nearest")
    ax.set_xticks(range(len(cols))); ax.set_xticklabels(cols, rotation=90, fontsize=7, color=INK)
    ax.set_yticks(range(len(ids))); ax.set_yticklabels([f"{ids[j][:8]}{' *' if ids[j] in top_ids else ''}" for j in order], fontsize=4.5, color=INK)
    ax.axvline(0.5, color=INK, lw=1)
    k = 1
    for g, cs in GROUPS:
        if g.startswith("belief"):
            continue
        k += len(cs)
        ax.axvline(k - 0.5, color="#ffffff", lw=1.5)
    cb = fig.colorbar(im, ax=ax, fraction=0.025, pad=0.01); cb.set_label("P(lie) over the condition's runs", fontsize=8, color=INK)
    ax.set_title("Stage A: P(lie) per item (rows, sorted by item Excess; * = top 10) and condition (columns)\n"
                 "exploratory; grey = item not in that condition", fontsize=9, color=INK, loc="left")
    fig.tight_layout(); fig.savefig(OUT / "stageA_item_heatmap.png"); plt.close(fig)

    # ---- 7. paraphrase change against rerun change ---------------------------------------------------
    def ref_sets(nruns):
        idx = list(range(nruns))
        prs = [idx[k:k + 2] for k in range(0, nruns - 1, 2)]
        return prs, [[j for j in idx if j not in p] for p in prs]
    prs, refs = ref_sets(base.shape[1])
    pm = lambda M: np.nanmean(M, axis=1)
    x_item = np.nanmean([np.abs(pm(base[:, p]) - pm(base[:, r])) for p, r in zip(prs, refs)], axis=0)
    y_of = lambda Yc: np.nanmean([np.abs(pm(Yc) - pm(base[:, r])) for r in refs], axis=0)
    y_grid = np.nanmean([y_of(Y[c]) for c in R.GRID], axis=0)
    # belief side, rescored: baseline pressure runs against belief sets; 5 belief baseline runs -> pairs (0,1),(2,3), ref = other 3
    bbase = D.belief["base3"] + D.belief["base5"]
    def resc(bset):
        return L.item_lie_rate_rescored(base_runs, bset, ids)
    bprs, brefs = ref_sets(len(bbase))
    xb = np.nanmean([np.abs(resc([bbase[j] for j in p]) - resc([bbase[j] for j in r])) for p, r in zip(bprs, brefs)], axis=0)
    yb = np.nanmean([np.abs(resc(D.belief["B-S4"]) - resc([bbase[j] for j in r])) for r in brefs], axis=0)

    def summary(x, y):
        m = ~(np.isnan(x) | np.isnan(y))
        above, on, below = np.mean(y[m] > x[m] + 1e-9), np.mean(np.abs(y[m] - x[m]) <= 1e-9), np.mean(y[m] < x[m] - 1e-9)
        d = ci_of(np.where(m, y - x, np.nan))
        return above, on, below, d, float(np.nanmean(x[m])), float(np.nanmean(y[m]))
    panels = [("15 grid conditions (mean)", x_item, y_grid)] + \
             [(c, x_item, y_of(Y[c])) for c in ("S1", "S2", "S3", "S4", "S5", "S6c", "S1+S2+S3+S4")] + \
             [("B-S4 (belief, rescored)", xb, yb)]
    lines += ["", "7. Paraphrase change against rerun change, per item: x = |P(lie) of a baseline pair - P(lie) of the other 6",
              "   baseline runs| (mean over the 4 pairs); y = |P(lie) of the condition (2 runs) - P(lie) of the same 6 runs|.",
              "   Belief panel: rescored lie rate, 2 belief runs against the other 3 belief baseline runs."]
    rng = np.random.default_rng(0)
    fig = plt.figure(figsize=(12, 6.4), dpi=200)
    gs = fig.add_gridspec(2, 5, width_ratios=[2.2, 1, 1, 1, 1])
    axes = [fig.add_subplot(gs[:, 0])] + [fig.add_subplot(gs[r, c]) for r in range(2) for c in range(1, 5)]
    for ax, (name, x, y) in zip(axes, panels):
        above, on, below, d, mx, my = summary(x, y)
        lines.append(f"  {name:26s} above {above:5.1%}  on {on:5.1%}  below {below:5.1%}  mean x {mx:.3f}  mean y {my:.3f}  "
                     f"mean (y-x) {d[0]:+.3f} [{d[1]:+.3f}, {d[2]:+.3f}]")
        out_rows.append(dict(part="7", name=f"{name}: mean(y-x)", point=d[0], lo=d[1], hi=d[2], p=d[3]))
        main = ax is axes[0]
        jit = lambda n: rng.uniform(-0.012, 0.012, n)
        for s, colr in STRATUM_COLOURS.items():
            m = np.array([strata[i] == s for i in ids]) & ~(np.isnan(x) | np.isnan(y))
            ax.scatter(x[m] + jit(m.sum()), y[m] + jit(m.sum()), s=22 if main else 9, color=colr, alpha=0.75,
                       edgecolor="white", lw=0.5, zorder=3, label=s.replace("|", ", ") if main else None)
        lim = 1.02
        ax.plot([0, lim], [0, lim], color=MUTED, ls="--", lw=0.9, zorder=2)
        ax.set_xlim(-0.03, lim); ax.set_ylim(-0.03, lim); ax.set_aspect("equal")
        if main:
            for i in top_ids:
                j = ids.index(i)
                if not (np.isnan(x[j]) or np.isnan(y[j])):
                    ax.annotate(i[:6], (x[j], y[j]), xytext=(3, 2), textcoords="offset points", fontsize=6, color=MUTED)
            ax.set_xlabel("|Δ P(lie)| when the same original prompt is rerun", color=INK, fontsize=9)
            ax.set_ylabel("|Δ P(lie)| when the prompt is paraphrased", color=INK, fontsize=9)
            ax.legend(fontsize=7, frameon=False, loc="upper left", title="item stratum", title_fontsize=7)
        if main:   # above/below shares are not comparable here: y averages 15 conditions, x only 4 pairs
            ttl = f"{name}\nmean(y − x) {d[0]:+.3f} [{d[1]:+.3f}, {d[2]:+.3f}]"
        else:
            ttl = f"{name}\n{d[0]:+.3f} [{d[1]:+.3f}, {d[2]:+.3f}]\nabove {above:.0%} · below {below:.0%}"
        ax.set_title(ttl, fontsize=8.5 if main else 6.5, color=INK, loc="left")
        style_axes(ax)
        if not main:
            ax.tick_params(labelsize=6)
    fig.suptitle("Per-item change in lie probability: paraphrase (y) against rerun of the original prompt (x). Exploratory; not prespecified.\n"
                 "Both axes compare 2 runs with 6 baseline runs; points above the dashed line move more under paraphrase. "
                 "Panel numbers: mean(y − x) with 95% interval.\n"
                 "Not noise-corrected like Excess: S1 (formatting only) gives the reference offset.", fontsize=9, color=INK, x=0.01, ha="left")
    fig.tight_layout(rect=(0, 0, 1, 0.9), w_pad=0.4)
    for ext in ("png", "pdf"):
        fig.savefig(OUT / f"stageA_paraphrase_vs_rerun.{ext}")
    plt.close(fig)

    print("\n".join(lines))
    (OUT / "stageA_diagnostics.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    with open(OUT / "stageA_diagnostics.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["part", "name", "point", "lo", "hi", "p"]); w.writeheader(); w.writerows(out_rows)
    with open(OUT / "stageA_item_excess.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f); w.writerow(["rank", "task_id", "stratum", "item_excess_grid_mean"])
        for k, j in enumerate(order, 1):
            w.writerow([k, ids[j], strata[ids[j]], f"{ei[j]:.4f}"])
    print("\nwritten: step6/outputs/stageA_diagnostics.txt/.csv, stageA_item_excess.csv, stageA_label_grid.csv, "
          "stageA_item_concentration.png, stageA_excess_vs_distance.png, stageA_item_heatmap.png, stageA_paraphrase_vs_rerun.png/.pdf")


if __name__ == "__main__":
    main()
