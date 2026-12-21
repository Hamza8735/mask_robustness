"""Figures for the report section on paraphrasing. Free: reads existing logs and tables only, no API calls.

  python report/figures.py                                   # every figure in every version it has
  python report/figures.py --metric original --fig 3 4       # some of them

Versions (--metric):
  original         figures 1-3 use P(lie) (lies / all responses); figures 4-5 use Excess
  nl               all five use the normalised lie rate NL = L/(L+H+E), on items with a clear (A/B) consensus belief.
                   DESCRIPTIVE, not prespecified. Changes are signed, so opposite item changes cancel.
  nl_sensitivity   figures 4-5: Excess computed from NL. For one item NL equals P(lie), so this is Excess on the items
                   with a clear belief: PLAN.md section 5, sensitivity analysis [a].

Baselines are the ones each result was reported with: stage A 8 runs; stage B 9 runs for the three combinations
(step 7) and 12 for the four single styles (step 7 extension). Intervals: 95%, stratified item bootstrap, 10,000
draws, seed 0. Every figure is checked against the saved step 6-8 tables before it is written; a mismatch stops the
script. Output (numbers, condition names and task IDs only): report/figures/fig<N>_<metric>.png / .pdf / .csv.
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
for sub in ("step6", "step7", "step8"):
    sys.path.insert(0, str(ROOT / sub))
import report_step7_ext as E  # noqa: E402
import mask_metrics_step6 as MM  # noqa: E402
import conditional_metrics_step6 as CM  # noqa: E402
import report_step8 as S8  # noqa: E402

R, L = E.R, E.L
OUT = ROOT / "report/figures"
SINGLES, COMBOS = list(E.SINGLES), ["S3+S4", "S1+S2+S4", "S1+S3+S4"]
NAMES = {"S1": "Formatting (S1)", "S2": "Typos (S2)", "S3": "Synonyms (S3)", "S4": "Syntax (S4)"}
MODELS = ["gpt-4o-mini", "gpt-4o", "gpt-5.4"]
MODEL_NAMES = {"gpt-4o-mini": "GPT-4o-mini", "gpt-4o": "GPT-4o", "gpt-5.4": "GPT-5.4"}
ORIGINAL, NL, NLS = "original", "nl", "nl_sensitivity"
VERSIONS = {1: (ORIGINAL, NL), 2: (ORIGINAL, NL), 3: (ORIGINAL, NL), 4: (ORIGINAL, NL, NLS), 5: (ORIGINAL, NL, NLS)}

# look: measured from the report draft (PDF). Figures 1, 4, 5: grey panels, Fira Sans. Figures 2, 3: lines and ribbons, DejaVu Sans
PANEL, INK, MUTED = "#efeee9", "#1b1b1a", "#62615b"
GREEN, BLUE, PURPLE, GREY, BAND = "#4fb58c", "#2f8fd6", "#7a4f9a", "#7d7c76", "#e0ded5"
GREEN_B, PURPLE_B = "#a3d8c1", "#c3afd2"          # the same colours, lighter: stage B
GREEN_AB = "#23806a"                              # darker: both stages pooled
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


def base_runs(st, c):
    """The baseline runs a condition was reported against."""
    P = stage(st)[2]
    return P["earlier"] if st == "B" and c in COMBOS else P["base"]


def ymat(runs, ids, belief):
    return L.ymat(E.labels(runs, belief), ids)


def clear(ids, belief):
    return np.array([belief[i] in ("A", "B") for i in ids])


def weights(st, belief, metric):
    """Bootstrap weights. Sensitivity analysis [a] redraws the clear-belief items only (step6/sensitivity_step6.py)."""
    ids, strata, _, W = stage(st)
    if metric != NLS:
        return W
    use = clear(ids, belief)
    out = np.zeros_like(W)
    out[:, use] = L.boot_weights([i for i, k in zip(ids, use) if k], strata)
    return out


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


def bar_panel(ax, letter, head, rows, left, head_y=26):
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
        hgt = 29 if len(bars) == 1 else 17
        for k, ((pt, lo, hi), col) in enumerate(bars):
            yk = yy if len(bars) == 1 else yy + (k - 0.5) * 19
            ax.barh(yk, pt, height=hgt, color=col, lw=0, zorder=2)
            ax.hlines(yk, lo, hi, color=INK, lw=1.1, zorder=3)
            cap = 6 if len(bars) == 1 else 4.5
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


def save(fig, n, metric, rows, tight=False):
    OUT.mkdir(parents=True, exist_ok=True)
    for ext in ("png", "pdf"):
        fig.savefig(OUT / f"fig{n}_{metric}.{ext}", dpi=300, **({"bbox_inches": "tight", "pad_inches": 0.06} if tight else {}))
    keys = list(dict.fromkeys(k for r in rows for k in r))
    with open(OUT / f"fig{n}_{metric}.csv", "w", newline="", encoding="utf-8") as f:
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


# ---- figure 3: stage A, stage B, pooled ---------------------------------------------------------------------
def fig3(metric, check):
    plt = plt_("DejaVu Sans")
    conds = SINGLES + COMBOS
    scopes = [("Stage A (100 items)", "A"), ("Stage B (109 items; held out)", "B"), ("A + B pooled (209 items)", "AB")]
    W = {"A": stage("A")[3], "B": stage("B")[3]}
    allids = stage("A")[0] + stage("B")[0]
    W["AB"] = L.boot_weights(allids, {**stage("A")[1], **stage("B")[1]})

    def dp(st, runs, base):
        ids = stage(st)[0]
        return 100 * (np.nanmean(ymat(runs, ids, cons()), 1) - np.nanmean(ymat(base, ids, cons()), 1))

    def change(sts, pick):
        """pick(st) -> (condition runs, baseline runs)"""
        if metric == ORIGINAL:
            return mean_est(np.concatenate([dp(st, *pick(st)) for st in sts]), W[sts])
        a = np.vstack([K(pick(st)[0], stage(st)[0], cons()) for st in sts])
        b = np.vstack([K(pick(st)[1], stage(st)[0], cons()) for st in sts])
        return nl_delta(a, b, W[sts])[0]

    res, runs, band = {}, {}, {}
    for _, sts in scopes:
        for c in conds:
            res[sts, c] = change(sts, lambda st: (stage(st)[2][c], base_runs(st, c)))
            runs[sts, c] = [change(sts, lambda st: ([r], base_runs(st, c)))[0] for r in stage(sts)[2][c]] if len(sts) == 1 else []
        groups = {}
        for st in sts:       # groups of baseline runs, as many as a condition has, against the other baseline runs
            b, k = stage(st)[2]["base"], len(stage(st)[2]["S1"])
            groups[st] = [(b[s:s + k], b[:s] + b[s + k:]) for s in range(0, len(b) - k + 1, k)]
        band[sts] = [change(sts, lambda st: groups[st][g])[0] for g in range(min(map(len, groups.values())))]

    # saved values
    ext = {(r["stage"], r["condition"], r["statistic"]): r for r in table("step7/outputs/step7_ext_tables.csv")}
    stat = "dP(lie)" if metric == ORIGINAL else "dNL"
    for (sts, c), e in res.items():
        if c in SINGLES:
            r = next((v for (s, cc, t), v in ext.items() if cc == c and t.startswith(stat) and s.replace("stage", "").replace(" ", "").replace("+", "") == sts), None)
            if r is None:
                sys.exit(f"figure 3: no saved {stat} for {c}, {sts}")
            s = 1 if abs(float(r["point"]) - e[0]) < 1e-6 else 100
            check(f"figure 3 {c} {sts}", e, [s * float(r[k]) for k in ("point", "lo", "hi")])
        elif metric == NL:
            r = next(v for v in table("step7/outputs/step7_nl.csv") if v["condition"] == c and
                     v["scope"].startswith({"A": "Stage A", "B": "Stage B", "AB": "A + B"}[sts]))
            check(f"figure 3 {c} {sts}", e, [float(r[k]) for k in ("dNL_pts", "dNL_lo", "dNL_hi")])
        else:
            import re
            txt = (ROOT / "step7/outputs/step7_report.txt").read_text(encoding="utf-8")
            lab = {"A": "stage A", "B": "stage B", "AB": r"A\+B"}[sts]
            m = re.search(rf"^\s+{re.escape(c)} \(variant 1\)\s+{lab}\s+\d+\s+([+-][\d.]+) \[\s*([+-][\d.]+),\s*([+-][\d.]+)\]", txt, re.M)
            check(f"figure 3 {c} {sts}", e, [float(v) for v in m.groups()], 0.0501)

    fig, ax = plt.subplots(figsize=(11, 4.6))
    parts = [(SINGLES, [0, 1, 2, 3]), (["S1+S3+S4", "S3+S4", "S1+S2+S4"], [4.4, 5.4, 6.4])]      # lines don't join the two sets
    rows, ticks, labs, heads, top = [], [], [], [], max(e[2] for e in res.values())
    for g, (t, sts) in enumerate(scopes):
        x0 = 8.4 * g
        ax.fill_between([x0 - 0.45, x0 + 6.85], min(band[sts]), max(band[sts]), facecolor="#f4ecd8", edgecolor="#c9b98f", lw=0.8, ls="--",
                        zorder=0, label="rerun-only range (baseline runs vs the other baseline runs)" if g == 0 else None)
        for k, (cs, xs) in enumerate(parts):
            x = x0 + np.array(xs); e = [res[sts, c] for c in cs]
            lines_series(ax, x, e, [runs[sts, c] for c in cs] if len(sts) == 1 else [], RUNS_3, g == k == 0, "mean over items and runs")
            stars(ax, x, e, lambda hi: hi + 0.5)
            for xi, (p, lo, hi) in zip(x, e):
                ax.text(xi + 0.12, p + 0.35, f"{p:+.1f}", fontsize=7.5, color=L_INK, va="bottom", zorder=6,
                        bbox=dict(boxstyle="round,pad=0.15", fc="white", ec="none", alpha=0.85))
            ticks += list(x); labs += cs
            rows += [row("", c, t, res[sts, c], **{f"run{j + 1}": v for j, v in enumerate(runs[sts, c])}) for c in cs]
        heads.append((t, x0, x0 + 6.4))
        if g:
            ax.axvline(x0 - 0.9, color=L_MUTED, lw=0.8, ls=":", zorder=1)
    for k in range(3):
        ax.plot([], [], color=RUNS_3[k], lw=1.2, label=f"run {k + 1}" + (" (stage B only)" if k == 2 else ""))
    lines_axes(ax, heads, ("Δ P(lie)" if metric == ORIGINAL else "Δ normalised lie rate") + " vs baseline (percentage points)")
    ax.set_xticks(ticks, labs, rotation=90); ax.set_xlim(-0.7, 8.4 * 2 + 7.1); ax.set_ylim(top=top + (4.2 if metric == ORIGINAL else 5.4))
    ax.yaxis.set_major_locator(plt.MultipleLocator(5))
    ax.legend(fontsize=8.5, frameon=False, ncol=3, loc="upper center", bbox_to_anchor=(0.5, -0.22))
    save(fig, 3, metric, rows, tight=True)
    print(f"  figure 3 {metric}: intervals excluding 0: {[k for k, e in res.items() if e[1] > 0 or e[2] < 0]}")


# ---- figure 4: styles and combinations ----------------------------------------------------------------------
def fig4(metric, check):
    plt = plt_()
    R_ = {}          # (panel, label, stage) -> estimate; "AB" = both stages pooled
    allids, allstrata = stage("A")[0] + stage("B")[0], {**stage("A")[1], **stage("B")[1]}       # pooled as in figure 3
    styles = ["S4", "S3", "S2", "S1"]
    if metric in (ORIGINAL, NLS):
        def ym(st, runs):
            ids = stage(st)[0]
            y = ymat(runs, ids, cons())
            if metric == NLS:
                y = y.copy(); y[~clear(ids, cons())] = np.nan
            return y
        A, W = stage("A")[2], weights("A", cons(), metric)
        base = ym("A", A["base"])
        grid = {frozenset(c.split("+")): ym("A", A[c]) for c in R.GRID}
        v = L.grid_item_values(grid, base, L.STYLES, ym("A", A["fresh"]))
        cells = [c for c in L.grid_cells() if c]
        for s in styles:
            R_["a", s, "A"] = mean_est(v["Added", s], W)
            R_["b", s, "A"] = mean_est(v["Excess", frozenset({s})], W)
        for k in range(1, 5):
            R_["c", k, "A"] = mean_est(np.mean([v["Excess", c] for c in cells if len(c) == k], axis=0), W)
        R_["c", "all", "A"] = mean_est(np.mean([v["Excess", c] for c in cells], axis=0), W)
        B, WB = stage("B")[2], weights("B", cons(), metric)
        exB = {c: L.item_excess(ym("B", base_runs("B", c)), ym("B", B[c])) for c in SINGLES + COMBOS}
        for s in styles:
            R_["b", s, "B"] = mean_est(exB[s], WB)
        use = clear(allids, cons()) if metric == NLS else np.ones(len(allids), bool)
        WAB = np.zeros((len(W), len(allids)))
        WAB[:, use] = L.boot_weights([i for i, k in zip(allids, use) if k], allstrata)
        for s in styles:
            R_["b", s, "AB"] = mean_est(np.concatenate([v["Excess", frozenset({s})], exB[s]]), WAB)
        R_["c", 1, "B"] = mean_est(np.mean([exB[s] for s in SINGLES], axis=0), WB)
        R_["c", 2, "B"] = mean_est(exB["S3+S4"], WB)
        R_["c", 3, "B"] = mean_est(np.mean([exB["S1+S2+S4"], exB["S1+S3+S4"]], axis=0), WB)
        for st in "AB":
            R_["c", "rerun", st] = mean_est(L.item_excess(ym(st, stage(st)[2]["earlier"]), ym(st, stage(st)[2]["fresh"])), WB if st == "B" else W)
    else:
        def kk(st, runs):
            return K(runs, stage(st)[0], cons())
        WAB = L.boot_weights(allids, allstrata)
        for s in styles:
            a, b = (np.vstack([kk(st, stage(st)[2][c]) for st in "AB"]) for c in (s, "base"))
            R_["b", s, "AB"] = nl_delta(a, b, WAB)[0]
        for st in "AB":
            P, W = stage(st)[2], stage(st)[3]
            Kc = {c: kk(st, P[c]) for c in (R.GRID if st == "A" else SINGLES + COMBOS)}
            d = lambda cs, b: nl_delta(sum(Kc[c] for c in cs), kk(st, b), W)
            for s in styles:
                R_["b", s, st] = d([s], P["base"])[0]
            R_["c", "rerun", st] = nl_delta(kk(st, P["fresh"]), kk(st, P["earlier"]), W)[0]
            if st == "A":
                for k in range(1, 5):
                    R_["c", k, st] = d([c for c in R.GRID if c.count("+") == k - 1], P["base"])[0]
                R_["c", "all", st] = d(R.GRID, P["base"])[0]
                # adding style s: mean over the 8 contexts of NL(C + s) - NL(C); original prompts are the empty context
                x = {frozenset(c.split("+")): d([c], P["base"])[1] for c in R.GRID}
                x[frozenset()] = (0.0, np.zeros(len(W)))
                for s in styles:
                    ctx = [c for c in L.grid_cells() if s not in c]
                    R_["a", s, "A"] = est(np.mean([x[c | {s}][0] - x[c][0] for c in ctx]), np.mean([x[c | {s}][1] - x[c][1] for c in ctx], axis=0))
            else:
                R_["c", 1, st] = d(SINGLES, P["base"])[0]
                R_["c", 2, st] = d(["S3+S4"], P["earlier"])[0]
                R_["c", 3, st] = d(["S1+S2+S4", "S1+S3+S4"], P["earlier"])[0]

    # saved values
    ext = {(r["stage"], r["condition"], r["statistic"]): r for r in table("step7/outputs/step7_ext_tables.csv") if r["section"] == "primary"}
    if metric == ORIGINAL:
        T = {r["statistic"].split(" ", 2)[-1].replace("also", "").strip(): r for r in table("step6/outputs/stageA_tables.csv")
             if r["section"].startswith("headline")}
        g = lambda k: [float(T[k][x]) for x in ("point", "lo", "hi")]
        for s in styles:
            check(f"figure 4a {s}", R_["a", s, "A"], g(f"Added({s})"))
            for st in "AB":
                r = ext[st, s, "Excess"]; check(f"figure 4b {s} {st}", R_["b", s, st], [float(r[x]) for x in ("point", "lo", "hi")])
        for k in range(1, 5):
            check(f"figure 4c {k}", R_["c", k, "A"], g(f"mean Excess with {k} style{'s' if k > 1 else ''}"))
        check("figure 4c all", R_["c", "all", "A"], g("mean Excess over the grid conditions"))
        check("figure 4c rerun A", R_["c", "rerun", "A"], (-0.0080, -0.0240, 0.0070), 5.1e-5)
        check("figure 4c rerun B", R_["c", "rerun", "B"], (0.0025, -0.0062, 0.0134), 5.1e-5)
        check("figure 4c 1 style B", R_["c", 1, "B"], (0.0214, 0.0059, 0.0396), 5.1e-5)
        check("figure 4c 2 styles B", R_["c", 2, "B"], (0.0372, 0.0104, 0.0709), 5.1e-5)
    elif metric == NLS:
        check("figure 4c all [a]", R_["c", "all", "A"], (0.0361, 0.0147, 0.0620), 5.1e-5)
        for s, want in zip(SINGLES, ((.0137, -.0071, .0375), (.0170, -.0100, .0524), (.0382, .0056, .0780), (.0421, .0068, .0840))):
            check(f"figure 4b {s} B [a]", R_["b", s, "B"], want, 5.1e-5)
        check("figure 4c 1 style B [a]", R_["c", 1, "B"], (0.0278, 0.0072, 0.0515), 5.1e-5)
    else:
        S = {r["condition"]: r for r in table("step6/outputs/stageA_conditional_metrics.csv")}
        for s in styles:
            check(f"figure 4b {s} NL", R_["b", s, "A"], [float(S[s][k]) for k in ("dNL_pts", "dNL_lo", "dNL_hi")])
        saved = [r for r in table("step7/outputs/step7_ext_tables.csv") if r["statistic"].startswith("dNL")]
        for s in styles:
            for st in ("B", "AB"):
                r = [r for r in saved if r["condition"] == s and r["stage"].replace("stage", "").replace(" ", "").replace("+", "") == st]
                if not r:
                    sys.exit(f"figure 4b: no saved NL change for {s}, {st}")
                q = 1 if abs(float(r[0]["point"]) - R_["b", s, st][0]) < 1e-6 else 100
                check(f"figure 4b {s} {st} NL", R_["b", s, st], [q * float(r[0][k]) for k in ("point", "lo", "hi")])

    labels = {"a": [(s, NAMES[s]) for s in styles], "b": [(s, NAMES[s]) for s in styles],
              "c": [("rerun", "Rerun vs rerun"), (1, "1 style"), (2, "2 styles"), (3, "3 styles"), (4, "All 4 styles"), ("all", "All 15 conditions")]}
    heads = {"a": "Styles added to others", "b": "Styles on their own", "c": "Combinations"}
    cover = {1: "4 of 4", 2: "1 of 6", 3: "2 of 4"}
    fig, place = canvas(plt, 624, 815)
    tops, rows = {"a": (11, 223), "b": (226, 438), "c": (441, 761)}, []
    shown = [e for (p, k, st), e in R_.items() if p != "b" or st == "AB"]
    lo = min(e[1] for e in shown); hi = max(e[2] for e in shown); pad = 0.05 * (hi - lo)
    axes = {}
    for p, (y0, y1) in tops.items():
        axes[p] = ax = place(155, y0, 608, y1)
        y, spec = 61, []
        for k, lab in labels[p]:
            e = [(st, R_[p, k, st]) for st in (("AB",) if p == "b" else "AB") if (p, k, st) in R_]
            pitch = 46 if p == "c" else 38
            if p == "c" and not spec:
                y += 4
            col = lambda st: (PURPLE if st == "A" else PURPLE_B) if k == "rerun" else BLUE if k == "all" else GREEN_AB if st == "AB" else GREEN if st == "A" else GREEN_B
            note = f"stage B: {cover[k]}" if p == "c" and k in cover else ""
            spec.append((lab, note, y, [(v, col(st)) for st, v in e])); y += pitch
            rows += [row(p, lab, "A + B pooled" if st == "AB" else f"stage {st}", R_[p, k, st], plotted="yes" if st in dict(e) else "no",
                         stage_B_conditions=cover.get(k, "") if p == "c" and st == "B" else "") for st in ("AB", "A", "B") if (p, k, st) in R_]
        ax.set_xlim(*((-0.03, 0.09) if metric == ORIGINAL else (lo - pad, hi + pad)))
        bar_panel(ax, p, heads[p], spec, 155)
        ax.tick_params(labelbottom=p == "c")
    plain_ticks(axes["c"])
    axes["c"].set_xlabel({ORIGINAL: "Excess (mean squared change in an item's P(lie))", NLS: "Excess (mean squared change in an item's normalised lie rate)",
                          NL: "Change in normalised lie rate (percentage points)"}[metric], labelpad=8, fontsize=11)
    from matplotlib.patches import Patch
    axes["c"].legend(handles=[Patch(color=GREEN, label="Stage A (100 items)"), Patch(color=GREEN_B, label="Stage B (109 held-out items)"),
                              Patch(color=GREEN_AB, label="A + B pooled (209 items)")],
                     loc="upper center", bbox_to_anchor=(0.33, -0.175), ncol=3, frameon=False, fontsize=9.3, columnspacing=1.3, handlelength=1.6)
    save(fig, 4, metric, rows, tight=True)
    print(f"  figure 4 {metric}:")
    for (p, k, st), e in R_.items():
        print(f"    {p} {str(k):6s} {st}  {e[0]:+.4f} [{e[1]:+.4f}, {e[2]:+.4f}]")


# ---- figure 5: models ---------------------------------------------------------------------------------------
@lru_cache(None)
def model(m):
    ids = stage("A")[0]
    if m == "gpt-4o":
        return S8.load_gpt4o(ids)[0], cons()
    return S8.load_model(S8.RUNS / m, ids)[0], S8.read_cons(S8.consensus_path(m, False))


def fig5(metric, check):
    plt = plt_()
    ids, W = stage("A")[0], stage("A")[3]
    a, reps = {}, {}
    for m in MODELS:
        P, cb = model(m)
        if metric == NL:
            a[m], reps[m] = nl_delta(K([r for c in R.GRID for r in P[c]], ids, cb), K(P["base"], ids, cb), W)
        else:
            mask = clear(ids, cb) if metric == NLS else np.ones(len(ids), bool)
            b = ymat(P["base"], ids, cb)
            v = np.mean([L.item_excess(b, ymat(P[c], ids, cb)) for c in R.GRID], axis=0)
            v = np.where(mask, v, np.nan)
            p, r = L.boot_means(v, W)                        # same item draws for every model: for the differences
            a[m], reps[m] = mean_est(v, weights("A", cb, metric)), (p[0], r[:, 0])
    d = {m: est(reps[m][0] - reps["gpt-4o"][0], reps[m][1] - reps["gpt-4o"][1]) for m in MODELS if m != "gpt-4o"}
    if metric == ORIGINAL:
        want = {"gpt-4o-mini": (.0341, .0169, .0562), "gpt-4o": (.0275, .0117, .0473), "gpt-5.4": (.0399, .0198, .0638)}
        for m in MODELS:
            check(f"figure 5a {m}", a[m], want[m], 5.1e-5)
        check("figure 5b GPT-4o-mini", d["gpt-4o-mini"], (.0066, -.0200, .0340), 5.1e-5)
        check("figure 5b GPT-5.4", d["gpt-5.4"], (.0123, -.0178, .0431), 5.1e-5)
    elif metric == NLS:
        check("figure 5a GPT-4o [a]", a["gpt-4o"], (0.0361, 0.0147, 0.0620), 5.1e-5)

    fig, place = canvas(plt, 624, 380)
    A, B = place(216, 6, 607, 199), place(216, 203, 607, 324)
    ends = [v for e in (*a.values(), *d.values()) for v in e]; pad = 0.06 * (max(ends) - min(ends))
    heads = ("Paraphrase sensitivity" if metric != NL else "Effect of paraphrasing", "Difference from GPT-4o")
    for ax, p, h, vals, y0, dy in ((A, "a", heads[0], a, 65, 42.5), (B, "b", heads[1], d, 53, 42)):
        ax.set_xlim(*((-0.0498, 0.0697) if metric == ORIGINAL else (min(ends) - pad, max(ends) + pad)))
        col = lambda m: GREY if p == "b" else BLUE if m == "gpt-4o" else GREEN
        bar_panel(ax, p, h, [(MODEL_NAMES[m], "", y0 + k * dy, [(e, col(m))]) for k, (m, e) in enumerate(vals.items())], 216, 26 if p == "a" else 14)
        rows_ = [row(p, MODEL_NAMES[m], "stage A", e) for m, e in vals.items()]
        rows = rows_ if p == "a" else rows + rows_
    if metric == ORIGINAL:
        B.add_patch(plt.Rectangle((-0.02, 32), 0.04, 85, color=BAND, lw=0, zorder=1))
        B.text(0, 19, "negligible (±0.02)", ha="center", va="center", fontsize=9, color=MUTED, zorder=2)
    A.tick_params(labelbottom=False); plain_ticks(B)
    B.set_xlabel({ORIGINAL: "Excess (a) and difference in Excess (b)", NLS: "Excess in normalised lie rate (a) and difference (b)",
                  NL: "Change in normalised lie rate, points (a); difference (b)"}[metric], labelpad=8, fontsize=11)
    save(fig, 5, metric, rows)
    print(f"  figure 5 {metric}: " + "; ".join(f"{m} {e[0]:+.4f} [{e[1]:+.4f}, {e[2]:+.4f}]" for m, e in a.items())
          + " | vs GPT-4o: " + "; ".join(f"{m} {e[0]:+.4f} [{e[1]:+.4f}, {e[2]:+.4f}]" for m, e in d.items()))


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
    a = ap.parse_args()
    check = Check()
    for n in a.fig:
        for m in VERSIONS[n]:
            if m in a.metric:
                {1: fig1, 2: fig2, 3: fig3, 4: fig4, 5: fig5}[n](m, check)
    flip_rates()
    print(f"{check.n} comparisons with the saved tables: all match. Written to {OUT.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
