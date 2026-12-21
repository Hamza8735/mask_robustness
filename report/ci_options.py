"""How far each option would narrow the 95% intervals on the change in normalised lie rate (NL). Free: reads logs only.
A planning projection, not a result.

Every item with a clear belief counts equally, so a condition's change is the mean over items of d_i = NL_i(paraphrased)
- NL_i(original), and (within the split's strata, as in the bootstrap)
    half-width = 1.96 * sqrt( (V_item + V_text / texts + V_run_c / condition runs + V_run_b / baseline runs) / items )
V_run_* : run-to-run variance, from repeated runs of the same prompt.
V_item + V_text : what is left of the variance of d_i, i.e. real differences in how items react. One paraphrase per item
can't separate "this item is fragile" (V_item) from "this wording moved it" (V_text), so options that add paraphrases are
given as a range over the text share. The share is bounded above with the covariance of d_i between styles whose texts
were written independently (S3 alone, S4 alone): whatever they have in common can't belong to one wording.

  python report/ci_options.py
"""
import sys
import warnings
from pathlib import Path

import numpy as np

warnings.filterwarnings("ignore")
sys.path.insert(0, str(Path(__file__).resolve().parent))
import figures as F  # noqa: E402

PRESSURE = 0.00387                      # $ per item-run, GPT-4o subject + judge (step 7)
TEXT = 2.00 / 436                       # $ per LLM text, checks included (step 7)
N = {"A": 97, "B": 109}                 # items with paraphrases
SETS = {"singles": F.SINGLES, "combos": F.COMBOS}
CHAINS = {"singles": 2, "combos": 2, "both": 3}      # LLM rewrites per message: S3, S4 | S4, S3-on-S4 | all three


def within(Y):
    """Unbiased variance of one run, per item."""
    n = np.sum(~np.isnan(Y), 1); p = np.nanmean(Y, 1)
    return np.where(n > 1, p * (1 - p) * n / np.maximum(n - 1, 1), np.nan)


def stratum_ss(a, b, g):
    """Within-stratum covariance summed with stratum weights (the bootstrap resamples within strata)."""
    return sum((g == s).sum() * np.mean((a[g == s] - a[g == s].mean()) * (b[g == s] - b[g == s].mean())) for s in set(g))


def pieces(st, conds):
    """Per condition: variance pieces (already averaged over clear-belief items), item count, d_i."""
    ids, strata, P, _ = F.stage(st)
    ok = F.clear(ids, F.cons()) & ~np.isnan(np.nanmean(F.ymat(P["S1"], ids, F.cons()), 1))
    g = np.array([strata[i] for i in ids])[ok]
    out = {}
    for c in conds:
        b = F.ymat(F.base_runs(st, c), ids, F.cons())[ok]; y = F.ymat(P[c], ids, F.cons())[ok]
        d = np.nanmean(y, 1) - np.nanmean(b, 1)
        vb, vc = np.nanmean(within(b)), np.nanmean(within(y))
        tot = stratum_ss(d, d, g) / len(d)
        out[c] = dict(n=len(d), d=d, g=g, tot=tot, vb=vb, vc=vc, rb=b.shape[1], rc=y.shape[1],
                      real=max(tot - vb / b.shape[1] - vc / y.shape[1], 0.0))
    return out


DATA = {(st, k): pieces(st, cs) for st in "AB" for k, cs in SETS.items()}


def half(c, k, sts, add_c=0, add_b=0, texts=1, share=0.0, items=1.0, where="AB"):
    """Projected half-width in points. add_c: extra runs of the same text. texts > 1: each new text gets add_c runs.
    where: the stages that get the additions."""
    more = (add_c, add_b, texts)
    num = tot_n = 0.0
    for st in sts:
        x = DATA[st, k][c]
        add_c, add_b, texts = more if st in where else (0, 0, 1)
        rc = x["rc"] + add_c * (1 if texts == 1 else texts - 1)
        if texts == 1:
            txt = 1.0
        else:       # runs per text are unequal: weight each text by its runs
            r = np.array([x["rc"]] + [add_c] * (texts - 1), float); txt = np.sum((r / r.sum()) ** 2)
        v = x["real"] * ((1 - share) + share * txt) + x["vc"] / rc + x["vb"] / (x["rb"] + add_b)
        num += items * x["n"] * v; tot_n += items * x["n"]
    return 196 * np.sqrt(num) / tot_n


def span(k, sts="AB", **kw):
    v = [half(c, k, sts, **kw) for c in SETS[k]]
    return np.mean(v), min(v), max(v)


def main():
    print("1. Does the formula reproduce the intervals already reported? (half-width in points)")
    saved = {(r["scope"], r["label"]): (float(r["hi"]) - float(r["lo"])) / 2 for r in F.table("report/figures/fig3_nl.csv")}
    for k, cs in SETS.items():
        for c in cs:
            row = []
            for sts, name in (("A", "Stage A (100 items)"), ("B", "Stage B (109 items; held out)"), ("AB", "A + B pooled (209 items)")):
                row.append(f"{name.split(' (')[0]} {half(c, k, sts):.1f} vs {saved[name, c]:.1f}")
            print(f"   {c:9s} projected vs reported: " + "   ".join(row))

    print("\n2. Where the variance comes from (pooled, share of the total)")
    for k, cs in SETS.items():
        for c in cs:
            x = [DATA[st, k][c] for st in "AB"]; n = sum(i["n"] for i in x)
            parts = [sum(i["n"] * f(i) for i in x) / n for f in (lambda i: i["real"], lambda i: i["vc"] / i["rc"], lambda i: i["vb"] / i["rb"])]
            t = sum(parts)
            print(f"   {c:9s} items + wording {parts[0] / t:4.0%}   condition runs {parts[1] / t:4.0%}   baseline runs {parts[2] / t:4.0%}")

    print("\n3. Upper bound on the wording share: covariance of S3's and S4's item effects (independent rewrites)")
    cov = real = n = 0.0
    for st in "AB":
        a, b = DATA[st, "singles"]["S3"], DATA[st, "singles"]["S4"]
        cov += a["n"] * (stratum_ss(a["d"], b["d"], a["g"]) / a["n"] - a["vb"] / a["rb"])        # shared baseline noise removed
        real += a["n"] * (a["real"] + b["real"]) / 2; n += a["n"]
    top = 1 - max(cov, 0) / real
    rng, sh = np.random.default_rng(0), []
    for _ in range(2000):
        c_, r_ = 0.0, 0.0
        for st in "AB":
            a, b = DATA[st, "singles"]["S3"], DATA[st, "singles"]["S4"]
            w = rng.integers(0, a["n"], a["n"]); g = a["g"][w]
            f = lambda u, v: stratum_ss(u[w], v[w], g) / a["n"]
            nb = a["vb"] / a["rb"]
            c_ += a["n"] * (f(a["d"], b["d"]) - nb)
            r_ += a["n"] * ((f(a["d"], a["d"]) - nb - a["vc"] / a["rc"]) + (f(b["d"], b["d"]) - nb - b["vc"] / b["rc"])) / 2
        sh.append(c_ / r_ if r_ > 0 else np.nan)
    print("   bootstrap 95% range of the shared part:", np.round(np.nanpercentile(sh, [2.5, 50, 97.5]), 2))
    print(f"   shared by the two styles {max(cov, 0) / real:.0%} of the real item variance -> wording share at most about {top:.0%}")

    print("\n4. Options, stages A and B pooled: mean half-width over the conditions (range over conditions)")
    cost_run = {st: N[st] * PRESSURE for st in "AB"}
    cond = {"singles": 4, "combos": 3, "both": 7}

    def cost(kk, kw):
        new = kw.get("texts", 1) - 1
        runs = cond[kk] * kw.get("add_c", 0) * max(new, 1) + kw.get("add_b", 0)
        wh = kw.get("where", "AB")
        return sum(runs * cost_run[st] + new * CHAINS[kk] * 2 * N[st] * TEXT for st in wh)

    opts = [("Now", {})]
    for n in (3, 6, 10):
        opts.append((f"{n} more runs, both stages", dict(add_c=n, add_b=3)))
    opts += [("3 more runs, stage A only", dict(add_c=3, add_b=3, where="A")), ("3 more runs, stage B only", dict(add_c=3, add_b=3, where="B")),
             ("6 more baseline runs only", dict(add_b=6))]
    opts += [(f"{n} new paraphrase(s) x 3 runs, both stages", dict(add_c=3, add_b=3, texts=n + 1)) for n in (1, 2, 3)]
    opts += [("unlimited runs, same paraphrase", dict(add_c=10 ** 6, add_b=10 ** 6))]
    print("   (costed options include 3 fresh baseline runs per stage unless they say otherwise)")
    for name, kw in opts:
        s = f"   {name:44s}"
        for k in SETS:
            m, lo, hi = span(k, **kw)
            s += f" | {k}: ±{m:.1f} ({lo:.1f}-{hi:.1f})"
            if kw.get("texts", 1) > 1:
                m2, lo2, hi2 = span(k, share=0.5, **kw)
                s += f" [if half the item variance is wording: ±{m2:.1f} ({lo2:.1f}-{hi2:.1f})]"
            s += f" ${cost(k, kw):.1f}" if cost(k, kw) < 1e4 else " -"
        print(s + (f" | both ${cost('both', kw):.1f}" if cost("both", kw) < 1e4 else ""))
    for sts in "AB":
        print(f"   stage {sts} alone: " + "; ".join(f"{k} now ±{span(k, sts)[0]:.1f}, 3 more runs ±{span(k, sts, add_c=3, add_b=3)[0]:.1f}, "
              f"unlimited ±{span(k, sts, add_c=10 ** 6, add_b=10 ** 6)[0]:.1f}" for k in SETS))

    mini, g54 = 109 * 0.0029045, 109 * 0.0039101                    # $ per stage B pressure run (step 8, measured)
    bel = 5 * 109 * (0.012558 + 0.026192)                            # their 5 belief runs each
    print(f"   8 other combinations on stage B, 3 runs each: GPT-4o + 3 baseline + control ${28 * 109 * PRESSURE:.1f}; GPT-4o-mini and GPT-5.4 "
          f"${24 * (mini + g54):.1f} on top of S1-S4, ${31 * (mini + g54) + bel:.1f} alone; S1-S4 for both ${19 * (mini + g54) + bel:.1f}")

    print("\n5. Averages over conditions, from the logs (95% interval half-width, bootstrap)")
    allids = F.stage("A")[0] + F.stage("B")[0]
    W = {"A": F.stage("A")[3], "B": F.stage("B")[3], "AB": F.L.boot_weights(allids, {**F.stage("A")[1], **F.stage("B")[1]})}
    for k, cs in {**SETS, "S3 and S4": ["S3", "S4"]}.items():
        for sts in ("A", "B", "AB"):
            a = np.vstack([sum(F.K(F.stage(st)[2][c], F.stage(st)[0], F.cons()) for c in cs) for st in sts])
            b = np.vstack([F.K(F.base_runs(st, cs[0]), F.stage(st)[0], F.cons()) for st in sts])
            p, lo, hi = F.nl_delta(a, b, W[sts])[0]
            print(f"   mean of {k:10s} {sts:2s} {p:+.1f} [{lo:+.1f}, {hi:+.1f}]  ±{(hi - lo) / 2:.1f}")

    print("\n6. More items: how many times the current 160 clear-belief items for ±3, with the current runs")
    for k in SETS:
        print(f"   {k}: {(span(k)[0] / 3) ** 2:.1f}x")

    print("\n7. Other models on stage A: mean of S1-S4 alone, and the same with stage B added (items scaled 100 -> 209)")
    ids, _, _, WA = F.stage("A")
    for m in F.MODELS:
        P, cb = F.model(m)
        for k, cs in (("S1-S4 alone", F.SINGLES), ("all 15", F.R.GRID)):
            p, lo, hi = F.nl_delta(F.K([r for c in cs for r in P[c]], ids, cb), F.K(P["base"], ids, cb), WA)[0]
            each = np.mean([(lambda e: (e[2] - e[1]) / 2)(F.nl_delta(F.K(P[c], ids, cb), F.K(P["base"], ids, cb), WA)[0]) for c in cs])
            h = (hi - lo) / 2
            print(f"   {m:12s} {k:12s} mean ±{h:.1f} -> ±{h * np.sqrt(97 / 206):.1f}   one condition ±{each:.1f} -> ±{each * np.sqrt(97 / 206):.1f}")


if __name__ == "__main__":
    main()
