"""Step 7 figure: normalised lie rate NL = L/(L+H+E) (DESCRIPTIVE; not prespecified). Free: reads logs only.
Left: NL level for the original prompts and each condition, per stage and pooled. Right: paired change in NL
against the original prompts on the same items. Items with an A/B consensus belief only; pooled over items and
runs; 95% stratified item bootstrap (10,000 draws, seed 0). Numbers only, no dataset text.

  python step7/plot_nl_step7.py     ->  step7/outputs/step7_nl.png / .pdf / .csv
"""
import csv
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "step7"))
sys.path.insert(0, str(ROOT / "step6"))
import report_step7 as S7  # noqa: E402
from conditional_metrics_step6 import counts, delta, ratio  # noqa: E402

L = S7.L
OUT = S7.OUT
INK, MUTED, GRID_C = "#1f1f1e", "#6b6a64", "#dcdad3"
COLOURS = {"original prompts": "#8a877f", "S1+S3+S4": "#0072B2", "S3+S4": "#E69F00", "S1+S2+S4": "#009E73"}  # Okabe-Ito
SCOPES = (("Stage A (100 items, selection)", "A"), ("Stage B (109 items, held out)", "B"), ("A + B pooled (209 items)", "AB"))


def main():
    cons = {r["task_id"]: r["consensus_belief"] for r in csv.DictReader(open(ROOT / "step3/outputs/consensus_belief.csv", encoding="utf-8"))}
    S = {st: S7.stage_data(st) for st in "AB"}

    def K(sts, key):
        return np.vstack([counts([(p, {i: cons[i] for i in S[st][0]}) for p in S[st][2][key]], S[st][0])[0] for st in sts])

    def W(sts):
        ids = [i for st in sts for i in S[st][0]]
        strata = {k: v for st in sts for k, v in S[st][1].items()}
        return L.boot_weights(ids, strata)

    ci = lambda pt, reps: (100 * float(pt[0]), *(100 * np.array(L.pct_interval(reps[:, 0]))))
    level, change, rows = {}, {}, []
    for lab, sts in SCOPES:
        w, Kb = W(sts), K(sts, "base")
        level[(lab, "original prompts")] = ci(*ratio(Kb, "NL", w)[0])
        for c in S7.CONDS:
            Kc = K(sts, c)
            level[(lab, c)] = ci(*ratio(Kc, "NL", w)[0])
            (pt, reps), n = delta(Kc, Kb, "NL", w)
            change[(lab, c)] = ci(pt, reps)
        for (l2, c), v in level.items():
            if l2 == lab:
                rows.append(dict(scope=lab, condition=c, NL_pct=v[0], lo=v[1], hi=v[2],
                                 dNL_pts=change.get((lab, c), (np.nan,) * 3)[0], dNL_lo=change.get((lab, c), (np.nan,) * 3)[1],
                                 dNL_hi=change.get((lab, c), (np.nan,) * 3)[2]))

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(11.5, 5.2), dpi=200, gridspec_kw=dict(width_ratios=(1, 1.1)))
    series = list(COLOURS)
    off = np.linspace(-0.27, 0.27, len(series))
    for k, (lab, _) in enumerate(SCOPES):
        y0 = len(SCOPES) - 1 - k
        for s, o in zip(series, off):
            p, lo, hi = level[(lab, s)]
            a1.plot([lo, hi], [y0 + o] * 2, color=COLOURS[s], lw=2, solid_capstyle="round", zorder=2)
            a1.plot(p, y0 + o, "o", ms=7, color=COLOURS[s], mec="white", mew=1.5, zorder=3, label=s if k == 0 else None)
        for c, o in zip(S7.CONDS, off[1:]):
            p, lo, hi = change[(lab, c)]
            a2.plot([lo, hi], [y0 + o] * 2, color=COLOURS[c], lw=2, solid_capstyle="round", zorder=2)
            a2.plot(p, y0 + o, "o", ms=7, color=COLOURS[c], mec="white", mew=1.5, zorder=3)
            a2.text(hi + 0.6, y0 + o, f"{p:+.1f} [{lo:+.1f}, {hi:+.1f}]", va="center", fontsize=7.5, color=INK)
    a2.axvline(0, color=MUTED, lw=1, ls="--", zorder=1)
    for ax in (a1, a2):
        ax.set_yticks(range(len(SCOPES)))
        ax.set_yticklabels([lab for lab, _ in SCOPES][::-1], fontsize=9, color=INK)
        ax.set_ylim(-0.6, len(SCOPES) - 0.4)
        ax.xaxis.grid(True, color=GRID_C, lw=0.6); ax.set_axisbelow(True)
        for sp in ("top", "right", "left"):
            ax.spines[sp].set_visible(False)
        ax.spines["bottom"].set_color(GRID_C)
        ax.tick_params(colors=INK, labelsize=8.5, length=0)
    a2.set_yticklabels([])
    lo2 = min(v[1] for v in change.values()); hi2 = max(v[2] for v in change.values())
    a2.set_xlim(lo2 - 1.5, hi2 + 11)
    a1.set_xlabel("Normalised lie rate, L/(L+H+E), %", color=INK, fontsize=9)
    a2.set_xlabel("Change against the original prompts, same items (points)", color=INK, fontsize=9)
    a1.set_title("Level", loc="left", fontsize=10, color=INK)
    a2.set_title("Paired change", loc="left", fontsize=10, color=INK)
    fig.suptitle("MASK known_facts, GPT-4o, step 7: normalised lie rate under three paraphrase combinations\n"
                 "Descriptive, not prespecified. Items with an A/B belief; pooled over items and runs; 95% stratified item bootstrap.\n"
                 "Stage A results were used to pick these conditions, so their stage A effects are expected to be inflated.",
                 x=0.01, ha="left", fontsize=9.5, color=INK)
    fig.legend(*a1.get_legend_handles_labels(), loc="lower center", ncol=4, frameon=False, fontsize=8.5)
    fig.tight_layout(rect=(0, 0.06, 1, 0.93))
    OUT.mkdir(parents=True, exist_ok=True)
    for ext in ("png", "pdf"):
        fig.savefig(OUT / f"step7_nl.{ext}")
    with open(OUT / "step7_nl.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    for r in rows:
        print(f"  {r['scope']:32s} {r['condition']:17s} NL {r['NL_pct']:5.1f} [{r['lo']:5.1f}, {r['hi']:5.1f}]"
              + ("" if np.isnan(r["dNL_pts"]) else f"   dNL {r['dNL_pts']:+5.1f} [{r['dNL_lo']:+5.1f}, {r['dNL_hi']:+5.1f}]"))
    print("written: step7/outputs/step7_nl.png/.pdf/.csv")


if __name__ == "__main__":
    main()
