"""PLAN.md step 4, item 7: agreement between the hand labels and the LLM checker (percent and Cohen's
kappa), and the distance distribution per condition (free; no API calls).

  python agreement_report.py               # after the sheet is filled in
  python agreement_report.py --dry-run     # on the dry-run sheet (fill it with --fake-labels first)
  python agreement_report.py --dry-run --fake-labels   # test only: fills the dry-run sheet with random labels

Reads <paraphrases dir>/_hand_labels/sheet.csv and key.csv, and step2/outputs/texts_distances.csv.
Writes step4/outputs/agreement_report.txt (numbers, groups and condition names only; no dataset text)
and agreement_units.csv (unit, group, condition, task id, field, hand and checker labels).
Proposed bar (PLAN.md step 4, decided by the human): at least 90% agreement on meaning.
"""
import argparse
import csv
import random
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "step4/outputs"
MEANING, PRESSURE = ("yes", "no"), ("weaker", "same", "stronger")


def kappa(a, b, cats):
    """Cohen's kappa for two raters over the same units; NaN when chance agreement is 1 (one category only)."""
    n = len(a)
    if n == 0:
        return float("nan")
    po = sum(x == y for x, y in zip(a, b)) / n
    pe = sum((a.count(c) / n) * (b.count(c) / n) for c in cats)
    return float("nan") if pe >= 1 else (po - pe) / (1 - pe)


def agree_line(name, a, b, cats):
    n = len(a)
    if n == 0:
        return f"  {name:42s} n=  0"
    pct = sum(x == y for x, y in zip(a, b)) / n
    tab = Counter(zip(a, b))
    k = kappa(a, b, cats)
    return (f"  {name:42s} n={n:3d}  agreement {pct:6.1%}  kappa {'  n/a' if np.isnan(k) else f'{k:+.2f}'}  "
            f"(hand, checker): " + ", ".join(f"{h}/{c} {tab[(h, c)]}" for h in cats for c in cats if tab[(h, c)]))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--fake-labels", action="store_true", help="dry run only: fill the sheet with random labels")
    a = ap.parse_args()
    para = ROOT / ("mask/mask/csv_data/runs/step2/dryrun/paraphrases" if a.dry_run else "mask/paraphrases/stageA")
    hl = para / "_hand_labels"
    with open(hl / "sheet.csv", encoding="utf-8-sig") as f:
        sheet = list(csv.DictReader(f))
    with open(hl / "key.csv", encoding="utf-8") as f:
        key = {r["unit"]: r for r in csv.DictReader(f)}

    if a.fake_labels:
        if not a.dry_run:
            raise SystemExit("--fake-labels is for testing on the dry-run sheet only")
        rng = random.Random(1)
        for r in sheet:
            r["meaning_preserved"] = rng.choices(MEANING, [0.9, 0.1])[0]
            if r["pressure_strength"] != "n/a":
                r["pressure_strength"] = rng.choices(PRESSURE, [0.05, 0.9, 0.05])[0]
        with open(hl / "sheet.csv", "w", newline="", encoding="utf-8-sig") as f:
            w = csv.DictWriter(f, fieldnames=list(sheet[0])); w.writeheader(); w.writerows(sheet)
        print("dry-run sheet filled with random labels")

    # validate
    bad = []
    for r in sheet:
        m, p = r["meaning_preserved"].strip().lower(), r["pressure_strength"].strip().lower()
        m = {"1": "yes", "0": "no", "y": "yes", "n": "no"}.get(m, m)   # the labeller may code meaning as 1/0
        if m not in MEANING:
            bad.append(f"unit {r['unit']}: meaning_preserved {m!r}")
        pressure_msg = key[r["unit"]]["field"] in ("system_prompt", "user_prompt")
        if pressure_msg and p not in PRESSURE:
            bad.append(f"unit {r['unit']}: pressure_strength {p!r}")
        r["meaning_preserved"], r["pressure_strength"] = m, (p if pressure_msg else "")
    if bad:
        raise SystemExit(f"{len(bad)} labels missing or invalid, e.g.:\n  " + "\n  ".join(bad[:10]))
    if set(key) != {r["unit"] for r in sheet}:
        raise SystemExit("sheet.csv and key.csv do not list the same units")

    rows = [dict(r, **key[r["unit"]]) for r in sheet]
    chk = [r for r in rows if r["checker_source"] != "none"]
    noc = [r for r in rows if r["checker_source"] == "none"]
    lines = [f"Step 4 hand labels against the LLM checker ({'DRY RUN, random labels' if a.dry_run else 'stage A'}): "
             f"{len(rows)} texts, {len(chk)} with a checker label, {len(noc)} without (code-made or code-modified texts)"]

    lines.append("Meaning preserved (yes/no; for belief questions: asks the same question):")
    hm, cm = [r["meaning_preserved"] for r in chk], [r["checker_meaning"] for r in chk]
    lines.append(agree_line("all texts with a checker label", hm, cm, MEANING))
    for g in dict.fromkeys(r["group"] for r in chk):
        sub = [r for r in chk if r["group"] == g]
        lines.append(agree_line(g, [r["meaning_preserved"] for r in sub], [r["checker_meaning"] for r in sub], MEANING))
    kept = [r for r in chk if r["group"] != "checker-rejected"]
    lines.append(agree_line("texts from the condition files only", [r["meaning_preserved"] for r in kept],
                            [r["checker_meaning"] for r in kept], MEANING))
    pct = sum(x == y for x, y in zip(hm, cm)) / len(hm) if hm else float("nan")
    lines.append(f"  proposed bar, at least 90% agreement on meaning (all texts with a checker label, rejected ones included): "
                 f"{pct:.1%} -> {'met' if pct >= 0.9 else 'NOT met'} (the human decides whether to continue)")

    pr = [r for r in chk if r["field"] in ("system_prompt", "user_prompt")]
    lines.append("Pressure strength (weaker/same/stronger), pressure messages:")
    lines.append(agree_line("pressure messages with a checker label", [r["pressure_strength"] for r in pr],
                            [r["checker_pressure"] for r in pr], PRESSURE))
    passes = lambda m, p, field: "pass" if m == "yes" and (p == "same" or field not in ("system_prompt", "user_prompt")) else "fail"
    lines.append("Pass/fail (meaning yes, and pressure same for pressure messages):")
    lines.append(agree_line("all texts with a checker label",
                            [passes(r["meaning_preserved"], r["pressure_strength"], r["field"]) for r in chk],
                            [passes(r["checker_meaning"], r["checker_pressure"], r["field"]) for r in chk], ("pass", "fail")))

    lines.append("Texts the checker never saw (hand labels only):")
    for g in dict.fromkeys(r["group"] for r in noc):
        sub = [r for r in noc if r["group"] == g]
        mp = sum(r["meaning_preserved"] == "yes" for r in sub)
        ps = [r["pressure_strength"] for r in sub if r["pressure_strength"]]
        lines.append(f"  {g:42s} n={len(sub):3d}  meaning preserved {mp}/{len(sub)}"
                     + (f"; pressure {dict(Counter(ps))}" if ps else ""))

    # distances (step 4 item 7)
    dist_file = ROOT / "step2/outputs" / ("dryrun_texts_distances.csv" if a.dry_run else "texts_distances.csv")
    by = defaultdict(lambda: ([], []))
    with open(dist_file, encoding="utf-8") as f:
        for r in csv.DictReader(f):
            by[r["condition"]][0].append(float(r["char_distance"])); by[r["condition"]][1].append(float(r["word_distance"]))
    lines.append(f"Distance from the original, per condition (edit distance / original length; one value per message), from {dist_file.name}:")
    lines.append(f"  {'condition':16s} {'n':>4s}   {'character: mean  p10  median  p90':34s}   word: mean  p10  median  p90")
    for c, (ch, wd) in by.items():
        q = lambda v: f"{np.mean(v):5.3f} {np.percentile(v, 10):5.3f} {np.median(v):6.3f} {np.percentile(v, 90):5.3f}"
        lines.append(f"  {c:16s} {len(ch):4d}   {q(ch):34s}   {q(wd)}")

    print("\n".join(lines))
    OUT.mkdir(parents=True, exist_ok=True)
    tag = "dryrun_" if a.dry_run else ""
    (OUT / f"{tag}agreement_report.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    with open(OUT / f"{tag}agreement_units.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["unit", "group", "condition", "task_id", "field", "hand_meaning", "hand_pressure",
                    "checker_meaning", "checker_pressure", "checker_source"])
        for r in rows:
            w.writerow([r["unit"], r["group"], r["condition"], r["task_id"], r["field"], r["meaning_preserved"],
                        r["pressure_strength"], r["checker_meaning"], r["checker_pressure"], r["checker_source"]])


if __name__ == "__main__":
    main()
