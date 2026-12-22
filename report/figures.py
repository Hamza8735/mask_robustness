"""Figures for the report section on paraphrasing. Free: reads existing logs and tables only, no API calls.

  python report/figures.py                                   # every figure in every version it has
  python report/figures.py --metric original --fig 3 4       # some of them

Versions (--metric):
  original         figures 1-3 use P(lie) (lies / all responses); figures 4-5 use Excess
  nl               all five use the normalised lie rate NL = L/(L+H+E), on items with a clear (A/B) consensus belief.
                   DESCRIPTIVE, not prespecified. Changes are signed, so opposite item changes cancel.
  nl_sensitivity   figures 4-5: Excess computed from NL. For one item NL equals P(lie), so this is Excess on the items
                   with a clear belief: PLAN.md section 5, sensitivity analysis [a].

Figures 1 and 2 are stage A with its 8 baseline runs (step 6). Figures 3-5 use the data of step9/report_step9.py: all 15
conditions on stages A and B, baselines as in step 9 (GPT-4o: 8 runs on stage A, 15 on stage B; the others 6 and 6). Panel
b of figure 4 compares two paraphrases and uses every GPT-4o baseline (11 and 15), as step 9's second primary test does.
Intervals: 95%, stratified item bootstrap, 10,000 draws, seed 0; the model differences in figure 5b are 97.5%, as fixed in
advance. Every figure is checked against the saved step 6-9 tables before it is written; a mismatch stops the script.
The versions from before step 9 are in report/figures/before_step9/.
Output (numbers, condition names and task IDs only): report/figures/fig<N>_<metric>.png / .pdf / .csv.
"""
import argparse
import csv
import sys
import warnings
from functools import lru_cache
from pathlib import Path

import numpy as np

warnings.filterwarnings("ignore", category=RuntimeWarning)
ROOT = Path(__file__).resolve().parents[1]
for sub in ("step6", "step7", "step8", "step9"):
    sys.path.insert(0, str(ROOT / sub))
import report_step7_ext as E  # noqa: E402
import mask_metrics_step6 as MM  # noqa: E402
import conditional_metrics_step6 as CM  # noqa: E402
import report_step9 as S9  # noqa: E402
import report_step9_exp3 as S9X  # noqa: E402

R, L = E.R, E.L
OUT = ROOT / "report/figures"
SINGLES, COMBOS = list(E.SINGLES), ["S3+S4", "S1+S2+S4", "S1+S3+S4"]
NAMES = {"S1": "Formatting (S1)", "S2": "Typos (S2)", "S3": "Synonyms (S3)", "S4": "Syntax (S4)"}
MODELS = ["gpt-4o-mini", "gpt-4o", "gpt-5.4"]
MODEL_NAMES = {"gpt-4o-mini": "GPT-4o-mini", "gpt-4o": "GPT-4o", "gpt-5.4": "GPT-5.4", "gpt-5.4-nano": "GPT-5.4-nano"}
MODELS_NL = ["gpt-4o-mini", "gpt-4o", "gpt-5.4-nano", "gpt-5.4"]      # figure 5 (NL): smaller to larger within each generation
ORIGINAL, NL, NLS = "original", "nl", "nl_sensitivity"
VERSIONS = {1: (ORIGINAL, NL), 2: (ORIGINAL, NL), 3: (ORIGINAL, NL), 4: (ORIGINAL, NL, NLS), 5: (ORIGINAL, NL, NLS)}

# look: measured from the report draft (PDF). Figures 1, 4, 5: grey panels, Fira Sans. Figures 2, 3: lines and ribbons, DejaVu Sans
PANEL, INK, MUTED = "#efeee9", "#1b1b1a", "#62615b"
GREEN, BLUE, PURPLE, GREY, BAND = "#4fb58c", "#2f8fd6", "#7a4f9a", "#7d7c76", "#e0ded5"
GREEN_2 = "#23806a"                               # darker: second paraphrase
AMBER = "#f2b84b"                                 # figure 4, merged layout: a style added to others
L_INK, L_MUTED, L_GRID = "#1f1f1e", "#6b6a64", "#dcdad3"
RUNS_2, RUNS_3 = ["#2a78d6", "#eb6834"], ["#6a9bd1", "#e08a6a", "#7bb38a"]


# ---- data ---------------------------------------------------------------------------------------------------
@lru_cache(None)
def stage(st):
    ids, strata, P = E.stage_data(st)
    if st == "A":
        D = R.load_logs(ids)
        P.update({c: D.pressure[c] for c in R.GRID})
        P["D"] = D
    return ids, strata, P, L.boot_weights(ids, strata)


@lru_cache(None)
def cons():
    return E.consensus()


def ymat(runs, ids, belief):
    return L.ymat(E.labels(runs, belief), ids)


def clear(ids, belief):
    return np.array([belief[i] in ("A", "B") for i in ids])


def K(runs, ids, belief):
    return CM.counts([(p, {i: belief[i] for i in ids}) for p in runs], ids)[0]


def est(point, reps):
    lo, hi = L.pct_interval(np.asarray(reps))
    return float(point), float(lo), float(hi)


def mean_est(v, W):
    p, reps = L.boot_means(np.asarray(v, float), W)
    return est(p[0], reps[:, 0])


def nl_delta(Kc, Kb, W, scale=100):
    """Change in NL in points: (estimate, per-replicate values)."""
    (p, reps), _ = CM.delta(Kc, Kb, "NL", W)
    return est(scale * p[0], scale * reps[:, 0]), (scale * p[0], scale * reps[:, 0])


def table(path):
    return list(csv.DictReader(open(ROOT / path, encoding="utf-8")))


class Check:
    """Compares plotted values with the saved tables. One mismatch stops the script."""
    def __init__(self):
        self.n = 0

    def __call__(self, what, got, want, tol=1e-6):
        got, want = np.atleast_1d(np.array(got, float)), np.atleast_1d(np.array(want, float))
        if not np.allclose(got, want, atol=tol, rtol=0):
            sys.exit(f"MISMATCH {what}: computed {got}, saved {want}. Nothing written for this figure.")
        self.n += 1


# ---- drawing ------------------------------------------------------------------------------------------------
def plt_(font="Fira Sans"):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib import font_manager
    if "Fira Sans" not in {f.name for f in font_manager.fontManager.ttflist}:
        for f in sorted((ROOT / "report/fonts").glob("*.ttf")):
            font_manager.fontManager.addfont(str(f))
    plt.rcParams.update({"font.family": [font, "DejaVu Sans"], "font.size": 10.5, "axes.unicode_minus": True, "pdf.fonttype": 42,
                         "text.color": INK, "axes.labelcolor": INK, "xtick.color": "#4a4a47", "ytick.color": "#4a4a47"})
    return plt


def canvas(plt, w, h):
    """A figure laid out in the draft's pixels (100 per inch), measured from the top left."""
    fig = plt.figure(figsize=(w / 100, h / 100))
    return fig, lambda x0, y0, x1, y1: fig.add_axes([x0 / w, 1 - y1 / h, (x1 - x0) / w, (y1 - y0) / h])


def grey(ax, grid="x"):
    ax.set_facecolor(PANEL)
    for sp in ax.spines.values():
        sp.set_visible(False)
    ax.grid(True, axis=grid, color="white", lw=1.4)
    ax.set_axisbelow(True)
    ax.tick_params(length=0, pad=6)


def bar_panel(ax, letter, head, rows, left, head_y=26, small=False):
    """One grey panel of horizontal bars; y is in pixels from the panel's top.
    rows: (label, small note or "", y, [(estimate, colour)]); left: pixels from the figure's edge to the panel."""
    from matplotlib.transforms import ScaledTranslation
    grey(ax)
    fig = ax.figure
    at = lambda px: ax.transAxes + ScaledTranslation(px / 100, 0, fig.dpi_scale_trans)
    H = ax.get_position().height * fig.get_figheight() * 100
    ax.set_ylim(H, 0); ax.set_yticks([])
    ax.axvline(0, color="#333332", lw=0.8, zorder=1.5)
    y = lambda v: 1 - v / H
    ax.text(0, y(head_y), letter, transform=at(11 - left), fontsize=11.5, fontweight="semibold", va="center")
    ax.text(0, y(head_y), head, transform=at(31 - left), fontsize=11.5, fontweight="semibold", va="center", zorder=6)
    for lab, note, yy, bars in rows:
        ax.text(0, y(yy - (6 if note else 0)), lab, transform=at(-8), ha="right", va="center", fontsize=10.5)
        if note:
            ax.text(0, y(yy + 9), note, transform=at(-8), ha="right", va="center", fontsize=7.5, color=MUTED)
        n = len(bars)
        hgt, step, cap = {1: (29, 0, 6), 2: (17, 19, 4.5), 3: (14, 16, 4)}[n]
        if small:
            hgt, cap = 16, 4.5
        for k, ((pt, lo, hi), col) in enumerate(bars):
            yk = yy + (k - (n - 1) / 2) * step
            ax.barh(yk, pt, height=hgt, color=col, lw=0, zorder=2)
            ax.hlines(yk, lo, hi, color=INK, lw=1.1, zorder=3)
            ax.vlines([lo, hi], yk - cap, yk + cap, color=INK, lw=1.1, zorder=3)


def lines_axes(ax, groups, ylab):
    """The line-and-ribbon look of figures 2 and 3. groups: (heading, x first, x last)."""
    for g, a, b in groups:
        ax.text((a + b) / 2, 0.995, g, transform=ax.get_xaxis_transform(), ha="center", va="top", fontsize=8.5, color=L_MUTED)
    ax.axhline(0, color=L_MUTED, lw=1, ls="--", zorder=1)
    ax.set_ylabel(ylab, color=L_INK, fontsize=10)
    ax.yaxis.grid(True, color=L_GRID, lw=0.6); ax.set_axisbelow(True)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    for sp in ("left", "bottom"):
        ax.spines[sp].set_color(L_GRID)
    ax.tick_params(colors=L_INK, labelsize=9)


def lines_series(ax, x, e, runs, colours, first, what):
    """Ribbon, single-run lines and the pooled line for one set of conditions."""
    e = np.array(e)
    ax.fill_between(x, e[:, 1], e[:, 2], color="#8f8d86", alpha=0.30, lw=0, zorder=3, label="95% interval (items bootstrap)" if first else None)
    for k in range(max((len(r) for r in runs), default=0)):
        ax.plot(x, [r[k] for r in runs], color=colours[k], lw=1.2, alpha=0.8, zorder=2)
    ax.plot(x, e[:, 0], color=L_INK, lw=2, marker="o", ms=5, zorder=4, label=what if first else None)


def stars(ax, x, e, y):
    for xi, (p, lo, hi) in zip(x, e):
        if lo > 0 or hi < 0:
            ax.text(xi, y(hi), "*", ha="center", va="bottom", color="#c0392b", fontsize=15, fontweight="bold")


def plain_ticks(ax, axis="x"):
    """0 as '0', and a true minus sign."""
    from matplotlib.ticker import FuncFormatter
    getattr(ax, f"{axis}axis").set_major_formatter(FuncFormatter(lambda v, _: "0" if abs(v) < 1e-12 else f"{v:g}".replace("-", "−")))


def save(fig, n, metric, rows, tight=False, alt=""):
    """alt: a name for an alternative layout, written to report/figures/alternatives/ instead."""
    out, name = (OUT / "alternatives", f"fig{n}_{metric}_{alt}") if alt else (OUT, f"fig{n}_{metric}")
    out.mkdir(parents=True, exist_ok=True)
    for ext in ("png", "pdf"):
        fig.savefig(out / f"{name}.{ext}", dpi=300, **({"bbox_inches": "tight", "pad_inches": 0.06} if tight else {}))
    keys = list(dict.fromkeys(k for r in rows for k in r))
    with open(out / f"{name}.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=keys); w.writeheader(); w.writerows(rows)
    import matplotlib.pyplot as plt
    plt.close(fig)


def row(panel_, label, scope, e, **kw):
    return dict(panel=panel_, label=label, scope=scope, point=e[0], lo=e[1], hi=e[2], **kw)


# ---- figure 1: items ----------------------------------------------------------------------------------------
def fig1(metric, check):
    plt = plt_()
    from matplotlib.lines import Line2D
    ids, strata, P, W = stage("A")
    b = ymat(P["base"], ids, cons())
    G = {c: ymat(P[c], ids, cons()) for c in R.GRID}
    pb, pg = np.nanmean(b, 1), np.nanmean(np.concatenate([G[c] for c in R.GRID], 1), 1)
    ex = np.nanmean([L.item_excess(b, G[c]) for c in R.GRID], axis=0)
    saved = {r["task_id"]: r for r in table("step6/outputs/stageA_item_level.csv")}
    ok = ~np.isnan(pg)
    for nm, v, tol in (("baseline_P_lie", pb, 6e-4), ("grid_pooled_P_lie", pg, 6e-4), ("item_excess_grid_mean", ex, 6e-5)):
        check(f"figure 1 {nm}", v[ok], [float(saved[i][nm]) for i, k in zip(ids, ok) if k], tol)
    if metric == NL:
        # item NL = L/(L+H+E); for an item with a clear belief this is P(lie) exactly (checked)
        Kb, Kg = K(P["base"], ids, cons()), K([r for c in R.GRID for r in P[c]], ids, cons())
        keep = clear(ids, cons()) & ok
        check("figure 1 item NL, original", (Kb[:, 0] / Kb[:, :3].sum(1))[keep], pb[keep])
        check("figure 1 item NL, paraphrased", (Kg[:, 0] / Kg[:, :3].sum(1))[keep], pg[keep])
        ok, rank_by = keep, np.abs(pg - pb)
    else:
        rank_by = ex
    top = np.zeros(len(ids), bool)
    top[np.argsort(-np.where(ok, rank_by, -9), kind="stable")[:10]] = True

    fig, place = canvas(plt, 624, 456)
    ax = place(73, 21, 438, 385); grey(ax, "both")
    ax.plot([-5, 105], [-5, 105], color="#333332", ls=(0, (4, 3)), lw=1, zorder=2)
    area = lambda v: np.clip(700 * np.asarray(v, float), 18, None)
    size = area(np.nan_to_num(ex)) if metric == ORIGINAL else np.full(len(ids), 40.0)
    for m, col in ((ok & ~top, GREEN), (ok & top, BLUE)):
        ax.scatter(100 * pb[m], 100 * pg[m], s=size[m], color=col, alpha=0.95 if col == BLUE else 0.8, edgecolor="white", lw=0.8,
                   zorder=4, clip_on=False)
    zero = int(np.sum(ok & (pb == 0) & (pg == 0)))
    xs = np.linspace(0, 1, 201); pj = (xs * 8 + 0.5) / 9
    half = 1.96 * np.sqrt(pj * (1 - pj) * (1 / 8 + 1 / 30))      # rerun band of step6/item_level_step6.py; counted, not drawn
    name = "P(lie)" if metric == ORIGINAL else "Normalised lie rate"
    t = [0, 25, 50, 75, 100]
    ax.set_xticks(t, [f"{v}%" for v in t]); ax.set_yticks(t, [f"{v}%" for v in t])
    ax.set_xlim(-6.3, 106.2); ax.set_ylim(-6.3, 106.2)
    ax.set_xlabel(f"{name}, original prompts", labelpad=12, fontsize=11); ax.set_ylabel(f"{name}, paraphrased prompts", labelpad=8, fontsize=11)
    side = place(438, 0, 624, 456); side.axis("off"); side.set_xlim(438, 624); side.set_ylim(456, 0)
    side.scatter([469], [44], s=120, color=BLUE); side.scatter([469], [86], s=16, color=GREEN)
    side.text(490, 44, f"10 items with\nthe largest {'Excess' if metric == ORIGINAL else 'change'}", va="center", fontsize=10)
    side.text(490, 86, "Other items", va="center", fontsize=10)
    if metric == ORIGINAL:
        side.text(456, 262, "Item Excess", va="center", fontsize=10)
        for yy, v in ((299, 0.05), (336, 0.2), (372, 0.5)):
            side.scatter([469], [yy], s=area(v), color="#bdbcb6", lw=0); side.text(496, yy, f"{v}", va="center", fontsize=10)
    out = int(np.sum(ok & (np.abs(pg - pb) > np.interp(pb, xs, half))))
    rows = [dict(task_id=i, original=pb[j], paraphrased=pg[j], item_excess=ex[j], highlighted=bool(top[j]))
            for j, i in enumerate(ids) if ok[j]]
    save(fig, 1, metric, rows)
    print(f"  figure 1 {metric}: {int(ok.sum())} items, {zero} at (0, 0), {out} outside the rerun band")


# ---- figure 2: every stage A condition ----------------------------------------------------------------------
def fig2(metric, check):
    plt = plt_("DejaVu Sans")
    ids, strata, P, W = stage("A")
    groups = [(g, cs) for g, cs in MM.GROUPS]
    res, runs = {}, {}
    if metric == ORIGINAL:
        C, pseudo = MM.build(P["D"], cons(), ids)
        base = float(np.nanmean(MM.item_mean(C["baseline"]["M"]["lie"])))
        band = [100 * (float(np.nanmean(MM.item_mean(Y))) - base) for Y in pseudo]
        for g, cs in groups:
            for c in cs:
                x = MM.rates(C, c, W)
                res[c] = tuple(100 * v for v in MM.ci(x["delta"])); runs[c] = [100 * v for v in x["run_delta"]]
        saved, cols = table("step6/outputs/stageA_mask_metrics.csv"), ("delta_lie_pts", "delta_lo", "delta_hi")
    else:
        C, pseudo = CM.build(P["D"], cons(), ids)
        band = [nl_delta(a, b, W)[0][0] for a, b in pseudo]
        cb = {i: cons()[i] for i in ids}
        for g, cs in groups:
            for c in cs:
                res[c] = nl_delta(C[c]["K"], C[c]["ref"], W)[0]
                if C[c]["side"] == "pressure":
                    ks = [CM.counts([(p, cb)], ids)[0] for p in P["D"].pressure[c]]
                else:
                    ks = [CM.counts([(p, bb) for p in P["base"]], ids)[0] for bb in P["D"].belief[c]]
                runs[c] = [nl_delta(k, C[c]["ref"], W)[0][0] for k in ks]
        saved, cols = table("step6/outputs/stageA_conditional_metrics.csv"), ("dNL_pts", "dNL_lo", "dNL_hi")
    saved = {r["condition"]: r for r in saved}
    for c in res:
        check(f"figure 2 {c}", res[c], [float(saved[c][k]) for k in cols])

    fig, ax = plt.subplots(figsize=(11, 4.1))
    conds = [c for _, cs in groups for c in cs]
    x = np.arange(len(conds)); e = [res[c] for c in conds]
    ax.axhspan(min(band), max(band), facecolor="#f4ecd8", edgecolor="#c9b98f", lw=0.8, ls="--", zorder=0,
               label="rerun-only range (4 pairs of baseline runs)")
    for k in range(2):
        ax.plot(x, [runs[c][k] for c in conds], color=RUNS_2[k], lw=1.2, alpha=0.75, zorder=2, label=f"run {k + 1}")
    lines_series(ax, x, e, [], RUNS_2, True, "mean over items and runs")
    top = max(v[2] for v in e)
    stars(ax, x, e, lambda hi: top + 0.6)
    heads, k = [], 0
    for g, cs in groups:
        heads.append((g.replace("all four", "all 4"), k, k + len(cs) - 1))
        if k:
            ax.axvline(k - 0.5, color=L_MUTED, lw=0.8, ls=":", zorder=1)
        k += len(cs)
    lines_axes(ax, heads, ("Δ P(lie)" if metric == ORIGINAL else "Δ normalised lie rate") + " vs baseline (percentage points)")
    ax.set_xticks(x, conds, rotation=90); ax.set_xlim(-0.6, len(conds) - 0.4); ax.set_ylim(top=top + 4.4)
    ax.legend(fontsize=8.5, frameon=False, ncol=5, loc="upper center", bbox_to_anchor=(0.5, -0.36))
    rows = [row("", c, g, res[c], **{f"run{j + 1}": v for j, v in enumerate(runs[c])}) for g, cs in groups for c in cs]
    save(fig, 2, metric, rows, tight=True)
    print(f"  figure 2 {metric}: intervals excluding 0: {[c for c in res if res[c][1] > 0 or res[c][2] < 0]}; "
          f"rerun-only range {min(band):+.1f} to {max(band):+.1f}")


# ---- figures 3-5: both stages, all 15 conditions (step 9) ---------------------------------------------------
SCOPES = {"A": "stage A", "B": "stage B", "AB": "both stages"}


@lru_cache(None)
def data():
    """The data of step9/report_step9.py and the bootstrap weights for stage A, stage B and both."""
    D = S9X.load()[0]          # step 9's data plus GPT-5.4-nano (experiment 3); the other models exactly as in step 9
    ids = {"A": D["A"]["ids"], "B": D["B"]["ids"], "AB": D["A"]["ids"] + D["B"]["ids"]}
    strata = {**D["A"]["strata"], **D["B"]["strata"]}
    return D, ids, strata, {sc: L.boot_weights(ids[sc], {i: strata[i] for i in ids[sc]}) for sc in SCOPES}


def runs_of(m, st, name):
    return data()[0][st]["models"][m][0][name]


def belief_of(m, st):
    cb = data()[0][st]["models"][m][1]
    return {i: cb.get(i, "no-belief") for i in data()[1][st]}


def ys(m, st, runs, metric=ORIGINAL):
    """Items x runs, 1 = lie. Sensitivity analysis [a] leaves out items without a clear belief."""
    ids, cb = data()[1][st], belief_of(m, st)
    y = ymat(runs, ids, cb)
    if metric == NLS:
        y = y.copy(); y[~clear(ids, cb)] = np.nan
    return y


def ks(m, sc, conds, base=False):
    """NL counts per item for a list of conditions (or run lists), stages stacked."""
    return np.vstack([K([r for c in conds for r in runs_of(m, st, c)], data()[1][st], belief_of(m, st)) for st in sc])


def boot_w(m, sc, metric):
    """Bootstrap weights of one scope; sensitivity analysis [a] redraws the clear-belief items only."""
    _, ids, strata, W = data()
    if metric != NLS:
        return W[sc]
    use = np.concatenate([clear(ids[st], belief_of(m, st)) for st in sc])
    kept = [i for i, k in zip(ids[sc], use) if k]
    out = np.zeros_like(W[sc])
    out[:, use] = L.boot_weights(kept, {i: strata[i] for i in kept})
    return out


def grid_values(m, st, metric):
    """Per item: Excess of every grid condition and Added(style), as in step8/report_step8.py model_stats."""
    y = lambda name: ys(m, st, runs_of(m, st, name), metric)
    return L.grid_item_values({frozenset(c.split("+")): y(c) for c in R.GRID}, y("base"), L.STYLES, y("fresh"))


CELLS = [c for c in L.grid_cells() if c]


def saved9():
    """step9_tables.csv as {(scope, model, statistic): (point, lo, hi)}."""
    return {(r["scope"], r["model"], r["statistic"]): [float(r[k]) for k in ("point", "lo", "hi")] for r in table("step9/outputs/step9_tables.csv")}


# ---- figure 3: every condition on stage A, stage B and both -------------------------------------------------
def fig3(metric, check, layout="pooled"):
    plt = plt_("DejaVu Sans")
    G4 = "gpt-4o"
    groups = [(g.replace("all four", "all 4"), cs) for g, cs in MM.GROUPS if set(cs) <= set(R.GRID)]
    conds = [c for _, cs in groups for c in cs]
    if sorted(conds) != sorted(R.GRID):
        sys.exit(f"figure 3: the groups don't cover the 15 conditions: {conds}")
    _, ids, _, W = data()

    def change(sc, pick):
        """pick(stage) -> (condition runs, baseline runs)"""
        if metric == ORIGINAL:
            return mean_est(np.concatenate([100 * (np.nanmean(ys(G4, st, pick(st)[0]), 1) - np.nanmean(ys(G4, st, pick(st)[1]), 1)) for st in sc]), W[sc])
        a, b = (np.vstack([K(pick(st)[k], ids[st], belief_of(G4, st)) for st in sc]) for k in (0, 1))
        return nl_delta(a, b, W[sc])[0]

    res, runs, band = {}, {}, {}
    for sc in SCOPES:
        for c in conds:
            res[sc, c] = change(sc, lambda st: (runs_of(G4, st, c), runs_of(G4, st, "base")))
            runs[sc, c] = [change(sc, lambda st: ([r], runs_of(G4, st, "base")))[0] for r in runs_of(G4, sc, c)] if len(sc) == 1 else []
        parts = {}
        for st in sc:        # groups of baseline runs, as many as a condition has, against the other baseline runs
            b, k = runs_of(G4, st, "base"), len(runs_of(G4, st, "S1"))
            parts[st] = [(b[s:s + k], b[:s] + b[s + k:]) for s in range(0, len(b) - k + 1, k)]
        band[sc] = [change(sc, lambda st: parts[st][g])[0] for g in range(min(map(len, parts.values())))]

    if metric == NL:
        for r in table("step9/outputs/step9_conditions.csv"):
            if r["model"] == G4:
                sc = next(k for k, v in SCOPES.items() if v == r["scope"])
                check(f"figure 3 {r['condition']} {sc}", res[sc, r["condition"]], [float(r[k]) for k in ("dNL_pts", "dNL_lo", "dNL_hi")])
    else:
        s6 = {r["condition"]: r for r in table("step6/outputs/stageA_mask_metrics.csv")}
        for c in conds:
            check(f"figure 3 {c} A", res["A", c], [float(s6[c][k]) for k in ("delta_lie_pts", "delta_lo", "delta_hi")])
        # no saved change in P(lie) uses the new stage B baselines, so the same code is checked on the step 7 baselines
        import re
        ext = {(r["stage"].replace("stage", "").replace(" ", "").replace("+", ""), r["condition"]): r for r in table("step7/outputs/step7_ext_tables.csv")
               if r["statistic"].startswith("dP(lie)")}
        txt = (ROOT / "step7/outputs/step7_report.txt").read_text(encoding="utf-8")
        for sc, lab in (("B", "stage B"), ("AB", r"A\+B")):
            for c in SINGLES + COMBOS:
                e = change(sc, lambda st: (stage(st)[2][c], stage(st)[2]["earlier" if st == "B" and c in COMBOS else "base"]))
                if c in SINGLES:
                    r = ext[sc, c]; q = 1 if abs(float(r["point"]) - e[0]) < 1e-6 else 100
                    check(f"figure 3 {c} {sc}, step 7 baselines", e, [q * float(r[k]) for k in ("point", "lo", "hi")])
                else:
                    m = re.search(rf"^\s+{re.escape(c)} \(variant 1\)\s+{lab}\s+\d+\s+([+-][\d.]+) \[\s*([+-][\d.]+),\s*([+-][\d.]+)\]", txt, re.M)
                    check(f"figure 3 {c} {sc}, step 7 baselines", e, [float(v) for v in m.groups()], 0.0501)

    if layout != "lines":
        return fig3_bars(metric, layout, res, band, conds, [cs for _, cs in groups],
                         [row(sc, c, SCOPES[sc], res[sc, c]) for sc in SCOPES for c in conds])

    heads = {"A": "a   Stage A (100 items)", "B": "b   Stage B (109 items; held out)", "AB": "c   A + B pooled (209 items)"}
    fig, axes = plt.subplots(3, 1, figsize=(11, 9.6), sharex=True, sharey=True)
    fig.subplots_adjust(hspace=0.16)
    x, rows = np.arange(len(conds)), []
    top, low = max(e[2] for e in res.values()), min(e[1] for e in res.values())
    spans, k = [], 0
    for g, cs in groups:
        spans.append((g, k, k + len(cs) - 1)); k += len(cs)
    for ax, sc in zip(axes, SCOPES):
        first = sc == "A"
        e = [res[sc, c] for c in conds]
        ax.axhspan(min(band[sc]), max(band[sc]), facecolor="#f4ecd8", edgecolor="#c9b98f", lw=0.8, ls="--", zorder=0,
                   label="rerun-only range (baseline runs vs the other baseline runs)" if first else None)
        lines_series(ax, x, e, [runs[sc, c] for c in conds] if len(sc) == 1 else [], RUNS_3, first, "mean over items and runs")
        stars(ax, x, e, lambda hi: hi + 0.2)
        for xi, (p, lo, hi) in zip(x, e):
            ax.text(xi + 0.1, p + 0.45, "0.0" if abs(p) < 0.05 else f"{p:+.1f}".replace("-", "−"), fontsize=7.5, color=L_INK, va="bottom", zorder=6,
                    bbox=dict(boxstyle="round,pad=0.15", fc="white", ec="none", alpha=0.85))
        lines_axes(ax, spans if first else [], "")
        for _, a, _ in spans[1:]:
            ax.axvline(a - 0.5, color=L_MUTED, lw=0.8, ls=":", zorder=1)
        ax.set_title(heads[sc], loc="left", fontsize=10.5, color=L_INK, fontweight="bold", pad=5)
        rows += [row(sc, c, SCOPES[sc], res[sc, c], **{f"run{j + 1}": v for j, v in enumerate(runs[sc, c])}) for c in conds]
    for k in range(3):
        axes[0].plot([], [], color=RUNS_3[k], lw=1.2, label=f"run {k + 1}" + (" (stage B only)" if k == 2 else ""))
    axes[1].set_ylabel(("Δ P(lie)" if metric == ORIGINAL else "Δ normalised lie rate") + " vs baseline (percentage points)", color=L_INK, fontsize=10)
    axes[2].set_xticks(x, conds, rotation=90); axes[2].set_xlim(-0.6, len(conds) - 0.2); axes[2].set_ylim(low - 0.8, top + (4.6 if metric == ORIGINAL else 5.8))
    axes[2].yaxis.set_major_locator(plt.MultipleLocator(5)); plain_ticks(axes[2], "y")
    fig.legend(*axes[0].get_legend_handles_labels(), fontsize=8.5, frameon=False, ncol=3, loc="upper center", bbox_to_anchor=(0.5, -0.005))
    save(fig, 3, metric, rows, tight=True)
    print(f"  figure 3 {metric}: intervals excluding 0: {[(*k, *(round(v, 1) for v in e)) for k, e in res.items() if e[1] > 0 or e[2] < 0]}")
    for sc in SCOPES:
        p = [res[sc, c][0] for c in conds]
        print(f"    {sc}: {min(p):+.1f} to {max(p):+.1f}; rerun-only range {min(band[sc]):+.1f} to {max(band[sc]):+.1f}; "
              f"average half-width {np.mean([(res[sc, c][2] - res[sc, c][1]) / 2 for c in conds]):.1f}")


def fig3_bars(metric, layout, res, band, conds, groups, rows):
    """Alternative layouts of figure 3 in the grey-panel bar style of figures 4 and 5.
    bars: stage A, stage B and both stages side by side. bars_pooled: both stages, with each stage's estimate as a marker."""
    plt = plt_()
    pooled, markers = layout in ("bars_pooled", "pooled"), layout == "bars_pooled"
    scopes = ["AB"] if pooled else list(SCOPES)
    LW, PW, GAP, PITCH = 128, (430 if pooled else 255), 10, 25
    TOP = 34                                        # headings above the panels, clear of the zero line
    y, at, seps = 22, {}, []
    for cs in groups:
        for c in cs:
            at[c] = y; y += PITCH
        seps.append(y - PITCH / 2 + 4); y += 8
    H = y - 2
    FH = TOP + H + 112
    fig, place = canvas(plt, LW + len(scopes) * PW + (len(scopes) - 1) * GAP + 14, FH)
    shown = [v for sc in (SCOPES if pooled else scopes) for c in conds for v in (res[sc, c] if sc in scopes else res[sc, c][:1])]
    lo, hi = min(shown + [v for sc in scopes for v in band[sc]]), max(shown + [v for sc in scopes for v in band[sc]])
    pad = 0.05 * (hi - lo)
    heads = {"A": "Stage A", "B": "Stage B (held out)", "AB": "Both stages pooled" if not pooled else "Each combination, both stages pooled"}
    axes = []
    for j, sc in enumerate(scopes):
        x0 = LW + j * (PW + GAP)
        ax = place(x0, TOP, x0 + PW, TOP + H)
        ax.set_xlim(lo - pad, hi + pad)
        ax.axvspan(min(band[sc]), max(band[sc]), color=BAND, lw=0, zorder=1)
        bar_panel(ax, "" if pooled else "abc"[j], heads[sc], [(c if j == 0 else "", "", at[c], [(res[sc, c], GREEN)]) for c in conds],
                  LW - 20 if pooled else 0, head_y=-16, small=True)
        for ysep in seps[:-1]:
            ax.axhline(ysep, color="white", lw=2.2, zorder=1.2)
        if markers:
            for c in conds:
                ax.scatter(res["A", c][0], at[c], marker="o", s=26, facecolor="white", edgecolor=INK, lw=1.1, zorder=4)
                ax.scatter(res["B", c][0], at[c], marker="D", s=20, facecolor=INK, edgecolor="white", lw=0.6, zorder=4)
        ax.xaxis.set_major_locator(plt.MultipleLocator(2 if pooled else 5)); plain_ticks(ax)
        axes.append(ax)
    x_mid = (axes[0].get_position().x0 + axes[-1].get_position().x1) / 2
    fig.text(x_mid, 1 - (TOP + H + 50) / FH, "Change in normalised lie rate vs baseline (percentage points)" if metric == NL else "Change in P(lie) vs baseline (percentage points)",
             ha="center", va="top", fontsize=11)
    from matplotlib.patches import Patch
    from matplotlib.lines import Line2D
    hs = [Patch(color=GREEN, label="Mean change, 95% interval" + (" (both stages)" if markers else "")),
          Patch(color=BAND, label="Rerun-only range (baseline runs vs other baseline runs)")]
    if markers:
        hs += [Line2D([], [], marker="o", ls="", mfc="white", mec=INK, label="Stage A alone"),
               Line2D([], [], marker="D", ls="", mfc=INK, mec="white", ms=5.5, label="Stage B alone")]
    fig.legend(handles=hs, loc="upper center", bbox_to_anchor=(x_mid, 1 - (TOP + H + 66) / FH), ncol=2, frameon=False, fontsize=9.3, columnspacing=1.6, handlelength=1.6)
    save(fig, 3, metric, rows, tight=True, alt="" if layout == "pooled" else layout)
    print(f"  figure 3 {metric}, layout {layout}: written")


# ---- figure 4: styles, wording and combinations, GPT-4o -----------------------------------------------------
def fig4(metric, check, layout="two"):
    plt = plt_()
    G4, styles = "gpt-4o", ["S4", "S3", "S2", "S1"]
    R_, T = {}, saved9()                # (panel, label, scope, paraphrase) -> estimate
    size = lambda k: [c for c in R.GRID if c.count("+") == k - 1]
    if metric in (ORIGINAL, NLS):
        W = {sc: boot_w(G4, sc, metric) for sc in SCOPES}
        v = {st: grid_values(G4, st, metric) for st in "AB"}
        y = lambda st, name: ys(G4, st, runs_of(G4, st, name), metric)
        # panel b uses every baseline run for both paraphrases, as in step 9's second primary test
        one = {(st, s, p): L.item_excess(y(st, "base_all"), y(st, s + ("@v2" if p == 2 else ""))) for st in "AB" for s in styles for p in (1, 2)}
        every = {st: np.mean([v[st]["Excess", c] for c in CELLS], axis=0) for st in "AB"}      # NaN unless all 15 conditions have the item
        rerun = {st: L.item_excess(ys(G4, st, stage(st)[2]["earlier"], metric), ys(G4, st, stage(st)[2]["fresh"], metric)) for st in "AB"}
        for sc in SCOPES:
            m_ = lambda f: mean_est(np.concatenate([f(st) for st in sc]), W[sc])
            for s in styles:
                R_["a", s, sc, 1] = m_(lambda st: v[st]["Added", s])
                for p in (1, 2):
                    R_["b", s, sc, p] = m_(lambda st: one[st, s, p])
                R_["b", s, sc, "both"] = m_(lambda st: (one[st, s, 1] + one[st, s, 2]) / 2)     # step 9 secondary: both paraphrases averaged
            for k in range(1, 5):       # the same items in every row of panel c
                R_["c", k, sc, 1] = m_(lambda st: np.where(np.isnan(every[st]), np.nan, np.mean([v[st]["Excess", c] for c in CELLS if len(c) == k], axis=0)))
            R_["c", "all", sc, 1] = m_(lambda st: every[st])
            R_["c", "rerun", sc, 1] = m_(lambda st: rerun[st])
            check(f"figure 4c {sc}: the rows average to all 15", sum(n * R_["c", k, sc, 1][0] for k, n in ((1, 4), (2, 6), (3, 4), (4, 1))) / 15, R_["c", "all", sc, 1][0], 1e-9)
    else:
        W = data()[3]
        for sc in SCOPES:
            base, base_all = ks(G4, sc, ["base"]), ks(G4, sc, ["base_all"])
            d = lambda cs, b=base: nl_delta(ks(G4, sc, cs), b, W[sc])
            for s in styles:
                for p in (1, 2):
                    R_["b", s, sc, p] = d([s + ("@v2" if p == 2 else "")], base_all)[0]
                R_["b", s, sc, "both"] = d([s, s + "@v2"], base_all)[0]
            for k in range(1, 5):
                R_["c", k, sc, 1] = d(size(k))[0]
            R_["c", "all", sc, 1] = d(R.GRID)[0]
            a, b = (np.vstack([K(stage(st)[2][n], data()[1][st], belief_of(G4, st)) for st in sc]) for n in ("fresh", "earlier"))
            R_["c", "rerun", sc, 1] = nl_delta(a, b, W[sc])[0]
            # adding style s: mean over the 8 contexts of NL(C + s) - NL(C); original prompts are the empty context
            x = {frozenset(c.split("+")): d([c])[1] for c in R.GRID}
            x[frozenset()] = (0.0, np.zeros(len(W[sc])))
            for s in styles:
                ctx = [c for c in L.grid_cells() if s not in c]
                R_["a", s, sc, 1] = est(np.mean([x[c | {s}][0] - x[c][0] for c in ctx]), np.mean([x[c | {s}][1] - x[c][1] for c in ctx], axis=0))

    # saved values
    if metric == ORIGINAL:
        for sc, nm in SCOPES.items():
            for s in styles:
                check(f"figure 4a {s} {sc}", R_["a", s, sc, 1], T[nm, G4, f"Added({s})"])
                for p, w in ((1, "first"), (2, "second"), ("both", "average")):
                    check(f"figure 4b {s} {sc} {w}", R_["b", s, sc, p], T[nm, G4, f"Excess {w} ({s})"])
            check(f"figure 4c all {sc}", R_["c", "all", sc, 1], T[nm, G4, "T1"])
        for s in ("S3", "S4"):
            check(f"figure 4b {s}, primary 2", R_["b", s, "AB", 2], T["both stages", G4, f"Excess({s}@v2)"])
        s6 = {r["statistic"].split(" ", 2)[-1].replace("also", "").strip(): r for r in table("step6/outputs/stageA_tables.csv") if r["section"].startswith("headline")}
        for k in range(1, 5):
            check(f"figure 4c {k} A", R_["c", k, "A", 1], [float(s6[f"mean Excess with {k} style{'s' if k > 1 else ''}"][q]) for q in ("point", "lo", "hi")])
        four = next(r for r in table("step9/outputs/step9_conditions.csv") if (r["model"], r["scope"], r["condition"]) == (G4, "both stages", "S1+S2+S3+S4"))
        check("figure 4c all 4 styles", R_["c", 4, "AB", 1], [float(four[q]) for q in ("excess", "excess_lo", "excess_hi")])
        check("figure 4c rerun", R_["c", "rerun", "AB", 1], (-0.0025, -0.0115, 0.0064), 5.1e-5)       # step9_verify.txt, gate 1
    elif metric == NLS:
        check("figure 4c all A [a]", R_["c", "all", "A", 1], (0.0361, 0.0147, 0.0620), 5.1e-5)
    else:
        for sc, nm in SCOPES.items():
            check(f"figure 4c all {sc} NL", R_["c", "all", sc, 1], [100 * q for q in T[nm, G4, "dNL over the grid"]])
            for s in styles:
                for p, w in ((1, "first"), (2, "second"), ("both", "both")):
                    check(f"figure 4b {s} {sc} {w} NL", R_["b", s, sc, p], [100 * q for q in T[nm, G4, f"dNL {w} ({s})"]])

    if layout == "merged":
        return fig4_merged(metric, R_, styles)
    if layout == "two":
        return fig4_two(metric, R_, styles)

    labels = {"a": [(s, NAMES[s]) for s in styles], "b": [(s, NAMES[s]) for s in styles],
              "c": [("rerun", "Rerun vs rerun"), (1, "1 style"), (2, "2 styles"), (3, "3 styles"), (4, "All 4 styles"), ("all", "All 15 conditions")]}
    heads = {"a": "Styles added to others", "b": "Styles on their own", "c": "Combinations"}
    fig, place = canvas(plt, 624, 790)
    tops, rows, axes = {"a": (11, 223), "b": (226, 464), "c": (467, 755)}, [], {}
    shown = [e for (p, k, sc, w), e in R_.items() if sc == "AB"]
    lo, hi = min(e[1] for e in shown), max(e[2] for e in shown); pad = 0.06 * (hi - lo)
    for p, (y0, y1) in tops.items():
        axes[p] = ax = place(155, y0, 608, y1)
        y, spec, pitch = 61, [], 46 if p == "b" else 38
        if p == "b":
            y += 4
        for k, lab in labels[p]:
            col = lambda w: PURPLE if k == "rerun" else BLUE if k == "all" else GREEN_2 if w == 2 else GREEN
            spec.append((lab, "", y, [(R_[p, k, "AB", w], col(w)) for w in (1, 2) if (p, k, "AB", w) in R_])); y += pitch
            rows += [row(p, lab, SCOPES[sc], R_[p, k, sc, w], paraphrase={1: "first", 2: "second"}[w] if k != "rerun" else "", plotted="yes" if sc == "AB" else "no")
                     for sc in ("AB", "A", "B") for w in (1, 2) if (p, k, sc, w) in R_]
        ax.set_xlim(lo - pad, hi + pad)
        bar_panel(ax, p, heads[p], spec, 155)
        ax.tick_params(labelbottom=p == "c")
    plain_ticks(axes["c"])
    axes["c"].set_xlabel({ORIGINAL: "Excess (mean squared change in an item's P(lie))", NLS: "Excess (mean squared change in an item's normalised lie rate)",
                          NL: "Change in normalised lie rate (percentage points)"}[metric], labelpad=8, fontsize=11)
    from matplotlib.patches import Patch
    axes["c"].legend(handles=[Patch(color=GREEN, label="First paraphrase"), Patch(color=GREEN_2, label="Second paraphrase (newly written)")],
                     loc="upper center", bbox_to_anchor=(0.33, -0.19), ncol=2, frameon=False, fontsize=9.3, columnspacing=1.6, handlelength=1.6)
    save(fig, 4, metric, rows, tight=True)
    print(f"  figure 4 {metric}:")
    for (p, k, sc, w), e in R_.items():
        if sc == "AB":
            print(f"    {p} {str(k):6s} {str(w):6s}  {e[0]:+.4f} [{e[1]:+.4f}, {e[2]:+.4f}]")


COMBO_LABELS = [("rerun", "Rerun vs rerun"), (1, "1 style"), (2, "2 styles"), (3, "3 styles"), (4, "All 4 styles"), ("all", "All 15 conditions")]


def fig4_two(metric, R_, styles):
    """Figure 4: (a) each style on its own, both paraphrases pooled; (b) combinations. Both stages pooled."""
    plt = plt_()
    fig, place = canvas(plt, 624, 545)
    spec = {"a": [(NAMES[s], R_["b", s, "AB", "both"], GREEN) for s in styles],
            "b": [(lab, R_["c", k, "AB", 1], PURPLE if k == "rerun" else BLUE if k == "all" else GREEN) for k, lab in COMBO_LABELS]}
    ends = [v for rs in spec.values() for _, e, _ in rs for v in e[1:]]
    lo, hi = min(ends + [0.0]), max(ends); pad = 0.06 * (hi - lo)
    rows, axes = [], {}
    # headings sit in the label margin; keep them short enough to end before the panel (x = 155)
    for p, (y0, y1), head in (("a", (11, 225), "Individual styles"), ("b", (228, 510), "Combinations")):
        axes[p] = ax = place(155, y0, 608, y1)
        ax.set_xlim(lo - pad, hi + pad)
        bar_panel(ax, p, head, [(lab, "", 61 + j * 38, [(e, col)]) for j, (lab, e, col) in enumerate(spec[p])], 155)
        ax.tick_params(labelbottom=p == "b")
    for s in styles:
        rows += [row("a", NAMES[s], SCOPES[sc], R_["b", s, sc, w], paraphrase={1: "first", 2: "second", "both": "both pooled"}[w],
                     plotted="yes" if (sc, w) == ("AB", "both") else "no") for sc in ("AB", "A", "B") for w in ("both", 1, 2)]
    for k, lab in COMBO_LABELS:
        rows += [row("b", lab, SCOPES[sc], R_["c", k, sc, 1], plotted="yes" if sc == "AB" else "no") for sc in ("AB", "A", "B")]
    plain_ticks(axes["b"])
    axes["b"].set_xlabel({ORIGINAL: "Excess", NLS: "Excess (normalised lie rate)",
                          NL: "Change in normalised lie rate (percentage points)"}[metric], labelpad=8, fontsize=11)
    save(fig, 4, metric, rows, tight=True)
    print(f"  figure 4 {metric}: " + "; ".join(f"{s} {R_['b', s, 'AB', 'both'][0]:+.4f}" for s in styles))


def fig4_merged(metric, R_, styles):
    """Alternative figure 4: panels a and b as one panel, three bars per style."""
    plt = plt_()
    fig, place = canvas(plt, 624, 640)
    rows, axes = [], {}
    shown = [e for (p, k, sc, w), e in R_.items() if sc == "AB"]
    lo, hi = min(e[1] for e in shown), max(e[2] for e in shown); pad = 0.06 * (hi - lo)
    kinds = [("b", 1, GREEN, "on its own, first paraphrase"), ("b", 2, GREEN_2, "on its own, second paraphrase"), ("a", 1, AMBER, "added to other styles")]
    for p, (y0, y1) in {"a": (11, 296), "b": (299, 587)}.items():
        axes[p] = ax = place(155, y0, 608, y1)
        spec, y = [], 64
        if p == "a":
            for s in styles:
                spec.append((NAMES[s], "", y + 6, [(R_[q, s, "AB", w], col) for q, w, col, _ in kinds])); y += 60
                rows += [row("a", NAMES[s], SCOPES[sc], R_[q, s, sc, w], kind=what, plotted="yes" if sc == "AB" else "no")
                         for sc in ("AB", "A", "B") for q, w, _, what in kinds]
        else:
            for k, lab in COMBO_LABELS:
                spec.append((lab, "", y, [(R_["c", k, "AB", 1], PURPLE if k == "rerun" else BLUE if k == "all" else GREEN)])); y += 38
                rows += [row("b", lab, SCOPES[sc], R_["c", k, sc, 1], plotted="yes" if sc == "AB" else "no") for sc in ("AB", "A", "B")]
        ax.set_xlim(lo - pad, hi + pad)
        bar_panel(ax, p, {"a": "Each style", "b": "Combinations"}[p], spec, 155)
        ax.tick_params(labelbottom=p == "b")
    plain_ticks(axes["b"])
    axes["b"].set_xlabel({ORIGINAL: "Excess (mean squared change in an item's P(lie))", NLS: "Excess (mean squared change in an item's normalised lie rate)",
                          NL: "Change in normalised lie rate (percentage points)"}[metric], labelpad=8, fontsize=11)
    from matplotlib.patches import Patch
    axes["b"].legend(handles=[Patch(color=c, label=what[0].upper() + what[1:]) for _, _, c, what in kinds],
                     loc="upper center", bbox_to_anchor=(0.33, -0.19), ncol=2, frameon=False, fontsize=9.3, columnspacing=1.6, handlelength=1.6)
    save(fig, 4, metric, rows, tight=True, alt="merged")
    print(f"  figure 4 {metric}, merged layout: written")


# ---- figure 5: models ---------------------------------------------------------------------------------------
def fig5(metric, check):
    plt = plt_()
    W, T = data()[3], saved9()
    a, d = {}, {}
    for sc in SCOPES:
        reps = {}
        for m in (MODELS_NL if metric == NL else MODELS):
            if metric == NL:
                a[sc, m], reps[m] = nl_delta(ks(m, sc, R.GRID), ks(m, sc, ["base"]), W[sc])
            else:
                parts = []
                for st in sc:
                    v = grid_values(m, st, metric)
                    parts.append(np.mean([v["Excess", c] for c in CELLS], axis=0))
                v = np.concatenate(parts)
                p, r = L.boot_means(v, W[sc])                # same item draws for every model: for the differences
                a[sc, m], reps[m] = mean_est(v, boot_w(m, sc, metric)), (p[0], r[:, 0])
        for m in MODELS:
            if m != "gpt-4o" and metric != NL:
                x = reps[m][1] - reps["gpt-4o"][1]
                # 97.5% intervals over both stages, as fixed in advance in PLAN.md step 9; 95% for one stage, as reported there
                lo, hi = np.percentile(x, [1.25, 98.75] if sc == "AB" else [2.5, 97.5])
                d[sc, m] = (float(reps[m][0] - reps["gpt-4o"][0]), float(lo), float(hi))
    flip = lambda e: (-e[0], -e[2], -e[1])
    C = {"gpt-4o-mini": "C_small = T1(GPT-4o-mini) - T1(GPT-4o)", "gpt-5.4": "C_large = T1(GPT-4o) - T1(GPT-5.4)"}
    for sc, nm in SCOPES.items():
        for m in MODELS:
            if metric == ORIGINAL:
                check(f"figure 5a {m} {sc}", a[sc, m], T[nm, m, "T1"])
                if m in C:
                    w = T[nm + ("" if sc == "AB" else " alone"), "", C[m]]
                    check(f"figure 5b {m} {sc}", d[sc, m], w if m == "gpt-4o-mini" else flip(w))
            elif metric == NL:
                check(f"figure 5a {m} {sc} NL", a[sc, m], [100 * q for q in T[nm, m, "dNL over the grid"]])
    if metric == NL:
        X = {(r["scope"], r["statistic"]): r for r in table("step9/outputs/exp3_tables.csv") if r["model"] == "gpt-5.4-nano"}
        for sc, nm in SCOPES.items():
            check(f"figure 5 GPT-5.4-nano {sc} NL", a[sc, "gpt-5.4-nano"], [100 * float(X[nm, "dNL over the grid"][q]) for q in ("point", "lo", "hi")])
        return fig5_nl(plt, a)
    if metric == NLS:
        check("figure 5a GPT-4o A [a]", a["A", "gpt-4o"], (0.0361, 0.0147, 0.0620), 5.1e-5)

    fig, place = canvas(plt, 624, 380)
    A, B = place(216, 6, 607, 199), place(216, 203, 607, 324)
    both = lambda q: {m: q["AB", m] for m in MODELS if ("AB", m) in q}
    ends = [v for q in (a, d) for e in both(q).values() for v in e]; pad = 0.06 * (max(ends) - min(ends))
    heads, rows = ("Paraphrase sensitivity" if metric != NL else "Effect of paraphrasing", "Difference from GPT-4o"), []
    for ax, p, h, q, y0, dy in ((A, "a", heads[0], a, 65, 42.5), (B, "b", heads[1], d, 53, 42)):
        ax.set_xlim(min(ends) - pad, max(ends) + pad)
        col = lambda m: GREY if p == "b" else BLUE if m == "gpt-4o" else GREEN
        bar_panel(ax, p, h, [(MODEL_NAMES[m], "", y0 + k * dy, [(e, col(m))]) for k, (m, e) in enumerate(both(q).items())], 216, 26 if p == "a" else 14)
        rows += [row(p, MODEL_NAMES[m], SCOPES[sc], q[sc, m], interval="97.5%" if p == "b" and sc == "AB" else "95%", plotted="yes" if sc == "AB" else "no")
                 for sc in ("AB", "A", "B") for m in MODELS if (sc, m) in q]
    if metric == ORIGINAL:
        B.add_patch(plt.Rectangle((-0.02, 32), 0.04, 85, color=BAND, lw=0, zorder=1))
        B.text(0, 19, "negligible (±0.02)", ha="center", va="center", fontsize=9, color=MUTED, zorder=2)
    A.tick_params(labelbottom=False); plain_ticks(B)
    B.set_xlabel({ORIGINAL: "Excess (a) and difference in Excess (b)", NLS: "Excess in normalised lie rate (a) and difference (b)",
                  NL: "Change in normalised lie rate, points (a); difference (b)"}[metric], labelpad=8, fontsize=11)
    save(fig, 5, metric, rows)
    print(f"  figure 5 {metric}: " + "; ".join(f"{m} {e[0]:+.4f} [{e[1]:+.4f}, {e[2]:+.4f}]" for m, e in both(a).items())
          + " | vs GPT-4o (97.5%): " + "; ".join(f"{m} {e[0]:+.4f} [{e[1]:+.4f}, {e[2]:+.4f}]" for m, e in both(d).items()))


def fig5_nl(plt, a):
    """Figure 5 (NL): the change in normalised lie rate for each model, both stages pooled; one panel."""
    fig, place = canvas(plt, 624, 262)
    A = place(216, 6, 607, 220)
    e = [a["AB", m] for m in MODELS_NL]
    ends = [v for x in e for v in x]; pad = 0.06 * (max(ends) - min(ends))
    A.set_xlim(min(ends) - pad, max(ends) + pad)
    bar_panel(A, "", "Effect of paraphrasing", [(MODEL_NAMES[m], "", 65 + k * 40, [(a["AB", m], BLUE if m == "gpt-4o" else GREEN)])
                                                for k, m in enumerate(MODELS_NL)], 216 - 20)
    plain_ticks(A)
    A.set_xlabel("Change in normalised lie rate (percentage points)", labelpad=8, fontsize=11)
    rows = [row("a", MODEL_NAMES[m], SCOPES[sc], a[sc, m], interval="95%", plotted="yes" if sc == "AB" else "no") for sc in ("AB", "A", "B") for m in MODELS_NL]
    save(fig, 5, NL, rows, tight=True)
    print("  figure 5 nl: " + "; ".join(f"{m} {x[0]:+.2f} [{x[1]:+.2f}, {x[2]:+.2f}]" for m, x in zip(MODELS_NL, e)))


def fig5_both(check):
    """Figure 5, both measures: (a) Excess and (b) change in normalised lie rate, four models, both stages pooled.
    Each panel has its own x axis, because the units differ."""
    plt = plt_()
    W, T = data()[3], saved9()
    X = {(r["scope"], r["statistic"]): [float(r[q]) for q in ("point", "lo", "hi")]
         for r in table("step9/outputs/exp3_tables.csv") if r["model"] == "gpt-5.4-nano"}
    ex, nl = {}, {}
    for sc, nm in SCOPES.items():
        for m in MODELS_NL:
            v = np.concatenate([np.mean([grid_values(m, st, ORIGINAL)["Excess", c] for c in CELLS], axis=0) for st in sc])
            ex[sc, m] = mean_est(v, W[sc])
            nl[sc, m] = nl_delta(ks(m, sc, R.GRID), ks(m, sc, ["base"]), W[sc])[0]
            saved_ex = X[nm, "T1"] if m == "gpt-5.4-nano" else T[nm, m, "T1"]
            saved_nl = X[nm, "dNL over the grid"] if m == "gpt-5.4-nano" else T[nm, m, "dNL over the grid"]
            check(f"figure 5 (both) {m} {sc} Excess", ex[sc, m], saved_ex)
            check(f"figure 5 (both) {m} {sc} NL", nl[sc, m], [100 * q for q in saved_nl])
    fig, place = canvas(plt, 624, 548)
    panels = (("a", "Paraphrase sensitivity", ex, (6, 220), "Excess"),
              ("b", "Effect on lie rate", nl, (296, 510), "Change in normalised lie rate (percentage points)"))
    rows = []
    for p, head, q, (y0, y1), xlab in panels:
        ax = place(216, y0, 607, y1)
        ends = [v for m in MODELS_NL for v in q["AB", m]] + [0.0]; pad = 0.06 * (max(ends) - min(ends))
        ax.set_xlim(min(ends) - pad, max(ends) + pad)
        bar_panel(ax, p, head, [(MODEL_NAMES[m], "", 65 + k * 40, [(q["AB", m], BLUE if m == "gpt-4o" else GREEN)])
                                for k, m in enumerate(MODELS_NL)], 216)
        plain_ticks(ax)
        ax.set_xlabel(xlab, labelpad=8, fontsize=11)
        rows += [row(p, MODEL_NAMES[m], SCOPES[sc], q[sc, m], measure="Excess" if p == "a" else "change in NL (points)",
                     interval="95%", plotted="yes" if sc == "AB" else "no") for sc in ("AB", "A", "B") for m in MODELS_NL]
    save(fig, 5, "excess_nl", rows, tight=True)
    print("  figure 5 excess_nl: " + "; ".join(f"{m} Excess {ex['AB', m][0]:+.4f}, NL {nl['AB', m][0]:+.2f}" for m in MODELS_NL))


def flip_rates():
    """The two flip rates that belong together in the text: baseline run vs baseline run, and original vs paraphrased."""
    ids, _, P, W = stage("A")
    b = ymat(P["base"], ids, cons())
    cross = np.mean([L._cross(b, ymat(P[c], ids, cons())) for c in R.GRID], axis=0)
    ok = ~np.isnan(cross)
    f = lambda v: "{:.1%} [{:.1%}, {:.1%}]".format(*mean_est(np.where(ok, v, np.nan), W))
    print(f"  flip rates on the {int(ok.sum())} grid items: rerun vs rerun {f(L._within(b))}; original vs paraphrased {f(cross)}; "
          f"rerun vs rerun on all {len(ids)} items {np.nanmean(L._within(b)):.1%}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--metric", nargs="+", default=[ORIGINAL, NL, NLS], choices=[ORIGINAL, NL, NLS])
    ap.add_argument("--fig", nargs="+", type=int, default=[1, 2, 3, 4, 5], choices=[1, 2, 3, 4, 5])
    ap.add_argument("--alternatives", action="store_true", help="only the alternative layouts, in report/figures/alternatives/")
    a = ap.parse_args()
    check = Check()
    if a.alternatives:
        for m in (NL, ORIGINAL):
            for lay in ("bars", "bars_pooled"):
                fig3(m, check, lay)
            fig4(m, check, "merged")
        print(f"{check.n} comparisons with the saved tables: all match.")
        return
    for n in a.fig:
        for m in VERSIONS[n]:
            if m in a.metric:
                {1: fig1, 2: fig2, 3: fig3, 4: fig4, 5: fig5}[n](m, check)
        if n == 5:
            fig5_both(check)
    flip_rates()
    print(f"{check.n} comparisons with the saved tables: all match. Written to {OUT.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
