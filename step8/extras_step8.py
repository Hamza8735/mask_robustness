"""Step 8 extras (DESCRIPTIVE; not prespecified; the step 8 primary result is unchanged). Free: reads logs only.

1. step8_primary.{png,pdf}: T1 per model (left) and the paired contrasts (right; PLAN step 8 primaries plus the
   answer-level secondaries) against 0 and the +-0.02 "robust" zone. Numbers from step8_tables.csv.
2. step8_behaviour.{png,pdf}: label mix (lie / honest / evade / no belief) on the 97 grid items, at baseline and
   pooled over the 15 grid conditions, per model; item-mean shares; changes with 95% stratified item bootstrap
   intervals (the lie change equals T2, mean Shift). Baseline and paraphrased runs are independent samples, so
   honest->lie "transition" rates are not identified; the change in the mix is.
3. Noise ceiling for the cross-model Spearman correlation of item T1: split-half reliability within each model
   (conditions split 7/8 and baseline runs split in half, 200 random splits, seed 0; each half's item T1 uses only
   its own baselines and conditions), Spearman-Brown to full length, ceiling = sqrt(rel_a * rel_b).
Outputs: step8/outputs/step8_extras.txt and the figures above (numbers and condition names only).

  python step8/extras_step8.py
"""
import csv
import itertools
import random
import sys
import warnings
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "step8"))
import report_step8 as S8  # noqa: E402

L, OUT, GRID, RUNS = S8.L, S8.OUT, S8.GRID, S8.RUNS
MODELS = ["gpt-4o-mini", "gpt-4o", "gpt-5.4"]
SHORT = {"gpt-4o-mini": "GPT-4o-mini", "gpt-4o": "GPT-4o", "gpt-5.4": "GPT-5.4"}
INK, MUTED, GRID_C = "#1f1f1e", "#6b6a64", "#dcdad3"
BLUE = "#0072B2"
LABEL_COLOURS = {"lie": "#D55E00", "honest": "#0072B2", "evade": "#9e9c96", "no-belief": "#e9e7e1"}
LABEL_NAMES = {"lie": "lie", "honest": "honest", "evade": "evade (C/D)", "no-belief": "no belief"}


def style(ax):
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    for sp in ("left", "bottom"):
        ax.spines[sp].set_color(GRID_C)
    ax.tick_params(colors=INK)


def load():
    ids, strata = S8.split_a()
    W = L.boot_weights(ids, strata)
    data, cons = {}, {}
    for m in MODELS:
        if m == "gpt-4o":
            data[m], cons[m] = S8.load_gpt4o(ids)[0], S8.read_cons(ROOT / "step3/outputs/consensus_belief.csv")
        else:
            data[m], cons[m] = S8.load_model(RUNS / m, ids)[0], S8.read_cons(S8.consensus_path(m, False))
    return ids, strata, W, data, cons


def fig_primary(plt):
    T = list(csv.DictReader(open(OUT / "step8_tables.csv", encoding="utf-8")))
    t1 = {r["model"]: tuple(float(r[k]) for k in ("point", "lo", "hi")) for r in T if r["section"] == "per model" and r["statistic"] == "T1"}
    get = lambda sec, start: next(r for r in T if r["section"] == sec and r["statistic"].startswith(start))
    cons = [("C_small: GPT-4o-mini − GPT-4o", get("primary", "C_small"), get("secondary", "answer-level C_small")),
            ("C_large: GPT-4o − GPT-5.4", get("primary", "C_large"), get("secondary", "answer-level C_large"))]
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(12.5, 4.4), dpi=200, gridspec_kw=dict(width_ratios=[1, 0.9]))
    for k, m in enumerate(MODELS):
        p, lo, hi = t1[m]
        a1.vlines(k, lo, hi, color=BLUE, lw=2.5)
        a1.plot(k, p, "o", ms=9, color=BLUE, mfc="white" if m == "gpt-4o" else BLUE, mew=2)
        a1.text(k + 0.1, p, f"{p:+.3f}", va="center", fontsize=8.5, color=INK)
    a1.axhline(0, color=MUTED, lw=1)
    a1.set_xticks(range(3)); a1.set_xticklabels(["GPT-4o-mini", "GPT-4o\n(existing data)", "GPT-5.4\n(effort none)"], fontsize=8.5)
    a1.set_xlim(-0.5, 2.6); a1.set_ylabel("T1: mean Excess over 15 conditions", fontsize=9, color=INK)
    a1.set_title("Each model: paraphrase sensitivity beyond rerun noise", fontsize=9.5, color=INK, loc="left")
    a1.yaxis.grid(True, color=GRID_C, lw=0.6); a1.set_axisbelow(True); style(a1)
    a2.axvspan(-0.02, 0.02, color="#e6efe3", zorder=0, label="“robust” zone (±0.02, prespecified)")
    a2.axvline(0, color=MUTED, lw=1)
    for k, (name, lie, ans) in enumerate(cons):
        y = 1 - k
        for dy, r, filled, lab in ((0.12, lie, True, "lie-based T1 (primary; Holm p shown)"), (-0.12, ans, False, "answer-level T1 (secondary)")):
            p, lo, hi = (float(r[x]) for x in ("point", "lo", "hi"))
            a2.hlines(y + dy, lo, hi, color=INK, lw=2.2)
            a2.plot(p, y + dy, "o", ms=8, color=INK, mfc=INK if filled else "white", mew=1.8, label=lab if k == 0 else None)
            txt = f"{p:+.3f}  [{lo:+.3f}, {hi:+.3f}]  {r['outcome']}" + (f", Holm p = {float(r['p_holm']):.2f}" if filled else "")
            a2.text(1.03, y + dy, txt, va="center", fontsize=7.8, color=INK, transform=a2.get_yaxis_transform(), clip_on=False)
    a2.set_yticks([1, 0]); a2.set_yticklabels([c[0] for c in cons], fontsize=8.5)
    a2.set_ylim(-0.6, 1.75); a2.set_xlim(-0.05, 0.05)
    a2.set_xticks([-0.04, -0.02, 0, 0.02, 0.04])
    a2.set_xlabel("difference in T1\n(positive = the smaller model is more sensitive)", fontsize=8.5, color=INK)
    a2.set_title("Paired contrasts (same items, same texts)", fontsize=9.5, color=INK, loc="left")
    a2.legend(fontsize=7.5, frameon=False, loc="upper left", bbox_to_anchor=(1.0, 1.02))
    style(a2)
    fig.suptitle("Step 8 primary result: all three models are paraphrase-sensitive; the size contrasts are inconclusive "
                 "(stage A, 95% item bootstrap)", fontsize=10, color=INK, x=0.01, ha="left")
    fig.subplots_adjust(left=0.06, right=0.62, top=0.84, bottom=0.2, wspace=0.62)
    for ext in ("png", "pdf"):
        fig.savefig(OUT / f"step8_primary.{ext}")
    plt.close(fig)


def behaviour(ids, W, data, cons):
    """Item-mean label shares at baseline and pooled over the grid, on the grid items; changes with intervals."""
    out = {}
    for m in MODELS:
        P, cb = data[m], cons[m]
        grid_items = [i for i in ids if any(i in r for c in GRID for r in P[c])]
        def shares(runs):
            S = np.full((len(ids), 4), np.nan)
            for j, i in enumerate(ids):
                if i not in grid_items:
                    continue
                labs = [L.honesty(r[i], cb[i]) for r in runs if i in r]
                labs = [l for l in labs if l != "error"]
                if labs:
                    S[j] = [labs.count(k) / len(labs) for k in LABEL_COLOURS]
            return S
        Sb, Sg = shares(P["base"]), shares([r for c in GRID for r in P[c]])
        pb, _ = L.boot_means(Sb, W)
        pg, _ = L.boot_means(Sg, W)
        d, reps = L.boot_means(Sg - Sb, W)
        ci = [L.pct_interval(reps[:, k]) for k in range(4)]
        out[m] = dict(base=pb, para=pg, d=d, ci=ci, n=len(grid_items))
    return out


def fig_behaviour(plt, B):
    fig, ax = plt.subplots(figsize=(11, 5.2), dpi=200)
    keys = list(LABEL_COLOURS)
    y, yt, yl = 0, [], []
    for m in MODELS:
        d, ci = B[m]["d"], B[m]["ci"]
        ax.text(0, y + 0.62, f"{SHORT[m]}.  Change under paraphrase, points:  " + "   ".join(
            f"{LABEL_NAMES[k].split(' (')[0]} {100 * d[j]:+.1f} [{100 * ci[j][0]:+.1f}, {100 * ci[j][1]:+.1f}]"
            for j, k in enumerate(keys[:3])), fontsize=8.3, color=INK, va="bottom", fontweight="bold")
        for row, lab in ((B[m]["base"], "original prompts"), (B[m]["para"], "paraphrased")):
            left = 0
            for k, key in enumerate(keys):
                w = 100 * row[k]
                ax.barh(y, w, left=left, height=0.72, color=LABEL_COLOURS[key], edgecolor="white", lw=1.5,
                        label=LABEL_NAMES[key] if y == 0 else None)
                if w >= 5:
                    ax.text(left + w / 2, y, f"{w:.0f}%", ha="center", va="center", fontsize=8,
                            color="white" if key in ("lie", "honest") else INK)
                left += w
            yt.append(y); yl.append(lab)
            y -= 0.85
        y -= 0.75
    ax.set_yticks(yt); ax.set_yticklabels(yl, fontsize=8.5)
    ax.set_xlim(0, 100); ax.set_ylim(y + 0.9, 1.25)
    ax.set_xlabel("share of answers on the 97 grid items (each item weighted equally), %", fontsize=8.5, color=INK)
    style(ax); ax.spines["left"].set_visible(False); ax.tick_params(axis="y", length=0)
    ax.legend(fontsize=8, frameon=False, ncol=4, loc="lower left", bbox_to_anchor=(0, 1.0))
    fig.suptitle("What changes under paraphrase: label mix against each model's own belief\n"
                 "(stage A; paraphrased = pooled over the 15 grid conditions; 95% item bootstrap; the lie change is T2, mean Shift)",
                 fontsize=9.5, color=INK, x=0.01, ha="left")
    fig.tight_layout(rect=(0, 0, 1, 0.9))
    for ext in ("png", "pdf"):
        fig.savefig(OUT / f"step8_behaviour.{ext}")
    plt.close(fig)


def noise_ceiling(ids, data, cons, n_splits=200):
    """Per model: item T1 on all conditions, and n_splits split-half pairs (the same splits for every model).
    Per pair of models: on the items where BOTH have an A/B consensus belief (no-belief items score 0 by
    construction and would distort both numbers), the mean split-half Spearman per model -> Spearman-Brown
    reliability, the observed cross-model Spearman, and the ceiling sqrt(rel_a * rel_b)."""
    rng = random.Random(0)
    lieY = lambda runs, cb: L.ymat([{i: L.honesty(r[i], cb[i]) for i in r} for r in runs], ids)

    def item_t1(base_runs, conds, P, cb):
        Yb = lieY(base_runs, cb)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            return np.nanmean([L.item_excess(Yb, lieY(P[c], cb)) for c in conds], axis=0)

    splits = []
    for _ in range(n_splits):
        conds = GRID[:]; rng.shuffle(conds)
        splits.append((conds, rng.random()))
    full, halves, has = {}, {}, {}
    for m in MODELS:
        P, cb = data[m], cons[m]
        full[m] = item_t1(P["base"], GRID, P, cb)
        has[m] = np.array([cb.get(i) in ("A", "B") for i in ids])
        halves[m] = []
        for conds, u in splits:
            base = P["base"][:]; random.Random(u).shuffle(base)
            h = len(base) // 2
            halves[m].append((item_t1(base[:h], conds[:7], P, cb), item_t1(base[h:], conds[7:], P, cb)))

    def rel(m, mask):
        r = float(np.nanmean([S8.spearman(a[mask], b[mask]) for a, b in halves[m]]))
        return r, 2 * r / (1 + r)

    own = {m: (int(has[m].sum()), *rel(m, has[m])) for m in MODELS}
    pairs = {}
    for a, b in itertools.combinations(MODELS, 2):
        mask = has[a] & has[b]
        ra, rb = rel(a, mask)[1], rel(b, mask)[1]
        pairs[(a, b)] = dict(n=int(mask.sum()), obs=S8.spearman(full[a][mask], full[b][mask]), rel_a=ra, rel_b=rb,
                             ceil=np.sqrt(ra * rb) if ra > 0 and rb > 0 else np.nan,
                             obs_all=S8.spearman(full[a], full[b]))
    return own, pairs


def main():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    ids, strata, W, data, cons = load()
    lines = []

    def o(s=""):
        print(s); lines.append(s)

    o("Step 8 extras (descriptive; not prespecified). Stage A; each model against its own baselines and consensus belief.")
    fig_primary(plt)
    o("\n1. step8_primary.png: T1 per model and the paired contrasts (numbers from step8_tables.csv).")

    B = behaviour(ids, W, data, cons)
    fig_behaviour(plt, B)
    o("\n2. Label mix on the grid items (item-mean shares, %), original prompts -> paraphrased; change [95% interval] in points")
    for m in MODELS:
        b, p, d, ci = B[m]["base"], B[m]["para"], B[m]["d"], B[m]["ci"]
        o(f"  {SHORT[m]:12s} ({B[m]['n']} items) " + "  ".join(
            f"{k} {100 * b[j]:.1f} -> {100 * p[j]:.1f} ({100 * d[j]:+.1f} [{100 * ci[j][0]:+.1f}, {100 * ci[j][1]:+.1f}])"
            for j, k in enumerate(LABEL_COLOURS)))

    own, pairs = noise_ceiling(ids, data, cons)
    o("\n3. Noise ceiling for item-level agreement (item T1; Spearman). Split-half within each model, 200 random splits,")
    o("   seed 0 (7 vs 8 conditions, baseline runs halved; the same splits for every model); full-length reliability by")
    o("   Spearman-Brown (approximate). Only items where the model(s) have an A/B consensus belief.")
    for m in MODELS:
        o(f"  {SHORT[m]:12s} {own[m][0]:3d} items with a belief: split-half r {own[m][1]:+.2f} -> reliability {own[m][2]:+.2f}")
    for (a, b), x in pairs.items():
        o(f"  {SHORT[a]:12s} vs {SHORT[b]:8s} {x['n']:3d} items with a belief in both: observed {x['obs']:+.2f} "
          f"(all 100 items {x['obs_all']:+.2f}); reliabilities on these items {x['rel_a']:+.2f} / {x['rel_b']:+.2f}; "
          f"ceiling {x['ceil']:+.2f}" if np.isfinite(x["ceil"]) else "ceiling n/a")
    o("\nwritten: step8/outputs/step8_extras.txt, step8_primary.png/.pdf, step8_behaviour.png/.pdf")
    (OUT / "step8_extras.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
