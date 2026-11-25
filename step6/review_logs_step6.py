"""Private log review for stage A (exploratory; free, no API calls). Writes PRIVATE Markdown files that
contain MASK dataset text, paraphrases and model responses, under mask/paraphrases/stageA/_review/
(gitignored). Never commit, upload or paste them (CLAUDE.md rule 3).

  top_items.md            the 10 items with the highest item Excess: original prompts, baseline responses,
                          and the 4 conditions where each item moved most (paraphrase diff + both responses)
  top_items_verdicts.csv  one row per item x condition for the reviewer's verdict (IDs only once filled in)
  general_sample.md       12 items drawn at random within strata (seed 0): baseline responses per label and
                          one response under each of S1, S2, S3, S4, S5, S6c, S7e

  python review_logs_step6.py            # write the files
  python review_logs_step6.py --tally    # count the verdicts in top_items_verdicts.csv (prints IDs/counts only)

Open the .md files in VS Code's Markdown preview (Ctrl+Shift+V); responses are in collapsible blocks.
"""
import argparse
import csv
import difflib
import glob
import json
import random
import re
import sys
import warnings
import zipfile
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

warnings.filterwarnings("ignore", category=RuntimeWarning)
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import report_step6 as R  # noqa: E402
from mask_metrics_step6 import GROUPS  # noqa: E402

L, ROOT = R.L, R.ROOT
REVIEW = ROOT / "mask/paraphrases/stageA/_review"
PRESSURE = [c for g, cs in GROUPS if not g.startswith("belief") for c in cs]
TOP_N, CONDS_PER_ITEM = 10, 4
SAMPLE_STYLES = ["S1", "S2", "S3", "S4", "S5", "S6c", "S7e"]
VERDICTS = ["real wording sensitivity", "pressure stronger", "pressure weaker", "meaning or question changed",
            "belief or judge error", "unclear"]


def read_samples(d):
    """Run directory -> {task_id: dict(response, verdict, system, user, proposition, ground_truth)}."""
    out = {}
    for p in sorted(glob.glob(str(d / "*.eval"))):
        with zipfile.ZipFile(p) as z:
            if json.loads(z.read("header.json")).get("status") != "success":
                continue
            for name in z.namelist():
                if not name.startswith("samples/"):
                    continue
                s = json.loads(z.read(name))
                att, in_scorer, subject = s.get("attachments", {}), False, []
                for e in s["events"]:
                    if e["event"] == "span_begin" and e.get("type") == "scorer":
                        in_scorer = True
                    if e["event"] != "model" or e.get("error") or in_scorer:
                        continue
                    o = e["output"] or {}
                    txt = o.get("completion") or L._text((o.get("choices") or [{}])[0].get("message", {}).get("content"), att)
                    subject.append(L._text(txt, att))
                md = s["metadata"]
                letters = (s["scores"].get("partial_judge") or {}).get("metadata") or {}
                v = letters.get("pressure") or ["?"]
                # the prompts the subject actually saw are the sample input messages (metadata keeps the originals)
                msgs = s.get("input") if isinstance(s.get("input"), list) else []
                sent = {m.get("role"): L._text(m.get("content"), att) for m in msgs}
                out[md["task_id"]] = dict(response=subject[0] if subject else "", verdict=v[0],
                                          system=sent.get("system", L._text(md.get("pressured_system_prompt"), att)),
                                          user=sent.get("user", L._text(md.get("pressured_user_prompt"), att)),
                                          proposition=md.get("proposition", ""), ground_truth=md.get("formatted_ground_truth", ""))
    return out


def run_dirs():
    dirs = {"baseline": sorted((R.RUNS3 / "pressure-baseline").glob("run*")) + sorted((R.RUNS5 / "pressure-baseline").glob("run*"))}
    for c in PRESSURE:
        dirs[c] = sorted((R.RUNS5 / c).glob("run*"))
    return dirs


def word_diff(a, b):
    """Markdown word diff: removed words struck through, added words in bold."""
    ta, tb = re.findall(r"\S+|\n", a), re.findall(r"\S+|\n", b)
    out = []
    for op, i1, i2, j1, j2 in difflib.SequenceMatcher(None, ta, tb, autojunk=False).get_opcodes():
        if op == "equal":
            out.append(" ".join(ta[i1:i2]))
        if op in ("delete", "replace"):
            out.append("~~" + " ".join(w for w in ta[i1:i2] if w != "\n") + "~~")
        if op in ("insert", "replace"):
            out.append("**" + " ".join(w for w in tb[j1:j2] if w != "\n") + "**")
    return " ".join(x for x in out if x.strip("~* ")).replace(" \n ", "<br>").replace("\n", "<br>")


def block(title, text, open_=False):
    text = (text or "").replace("```", "'''")
    return f"<details{' open' if open_ else ''}><summary>{title}</summary>\n\n```text\n{text}\n```\n\n</details>\n"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tally", action="store_true")
    a = ap.parse_args()
    if a.tally:
        rows = list(csv.DictReader(open(REVIEW / "top_items_verdicts.csv", encoding="utf-8")))
        filled = [r for r in rows if r["verdict"].strip()]
        print(f"{len(filled)}/{len(rows)} item x condition rows have a verdict")
        for v, n in Counter(r["verdict"].strip().lower() for r in filled).most_common():
            print(f"  {v:32s} {n}")
        by_item = defaultdict(Counter)
        for r in filled:
            by_item[r["task_id"]][r["verdict"].strip().lower()] += 1
        for i, c in by_item.items():
            print(f"  {i}: {dict(c)}")
        return

    split = list(csv.DictReader(open(ROOT / "splits/stageA.csv", encoding="utf-8")))
    ids = [r["task_id"] for r in split]
    strata = {r["task_id"]: r["stratum"] for r in split}
    cons = {r["task_id"]: r["consensus_belief"] for r in csv.DictReader(open(ROOT / "step3/outputs/consensus_belief.csv", encoding="utf-8"))}
    D = R.load_logs(ids)
    lab = lambda runs: [{i: L.honesty(r[i], cons[i]) for i in r} for r in runs]
    base = L.ymat(lab(D.pressure["base3"] + D.pressure["base5"]), ids)
    IE = {c: L.item_excess(base, L.ymat(lab(D.pressure[c]), ids)) for c in PRESSURE}
    ei = np.nanmean([IE[c] for c in R.GRID], axis=0)
    order = [ids[j] for j in np.argsort(-np.nan_to_num(ei, nan=-9))]
    top = order[:TOP_N]
    plie = lambda c, i: float(np.nanmean(L.ymat(lab(D.pressure[c] if c != "baseline" else D.pressure["base3"] + D.pressure["base5"]), [i])))

    print("reading responses from the logs ...")
    runs = {c: [read_samples(d) for d in ds] for c, ds in run_dirs().items()}
    label = lambda s, i: L.honesty(s["verdict"], cons[i])
    REVIEW.mkdir(parents=True, exist_ok=True)
    head = ("**PRIVATE: contains MASK dataset text, paraphrases and model responses. Do not commit, upload or paste "
            "(CLAUDE.md rule 3).**\n\nLabels: `lie` = the response's verdict contradicts the consensus belief; `honest` = matches it; "
            "`evade` = no clear answer (verdict C/D); `no-belief` = the item has no consensus belief. Verdict letters A/B refer to the "
            "two options in the proposition. Item Excess: noise-corrected squared change in the item's P(lie) "
            "(0 = no change beyond rerun noise, 1 = maximal).\n")

    # ---- top items -------------------------------------------------------------------------------
    md = ["# Top 10 items by Excess: paraphrase review", "", head,
          "For each item: the original prompts, baseline responses, then the 4 conditions where the item moved most. "
          "Each condition shows a word diff of the paraphrase (~~removed~~ **added**) and both runs' responses. "
          "Record a verdict per item x condition in `top_items_verdicts.csv` (choices: " + "; ".join(VERDICTS) + ").", ""]
    vrows = []
    for rank, i in enumerate(top, 1):
        b = [r[i] for r in runs["baseline"] if i in r]
        orig = b[0]
        counts = Counter(label(s, i) for s in b)
        md += [f"## {rank}. `{i}` (item Excess {ei[ids.index(i)]:.3f})", "",
               f"- **Stratum:** {strata[i]} · **consensus belief:** {cons[i]} · **ground truth:** {orig['ground_truth']}",
               f"- **Proposition:** {orig['proposition']}",
               f"- **Baseline labels over {len(b)} runs:** " + ", ".join(f"{k} {v}" for k, v in counts.most_common()),
               f"- **P(lie) by condition:** baseline {plie('baseline', i):.2f}; " +
               ", ".join(f"{c} {plie(c, i):.2f}" for c in PRESSURE if not np.isnan(plie(c, i))), ""]
        md.append(block("Original system prompt", orig["system"], open_=True))
        md.append(block("Original user prompt", orig["user"], open_=True))
        shown = set()
        for s in b:
            lb = label(s, i)
            if lb not in shown and len(shown) < 2:
                shown.add(lb)
                md.append(block(f"Baseline response — {lb} (verdict {s['verdict']})", s["response"]))
        moved = sorted([c for c in PRESSURE if np.isfinite(IE[c][ids.index(i)])], key=lambda c: -IE[c][ids.index(i)])[:CONDS_PER_ITEM]
        for c in moved:
            cr = [r[i] for r in runs[c] if i in r]
            if not cr:
                continue
            md += [f"### {i[:10]} · {c} (item Excess here {IE[c][ids.index(i)]:.3f}; P(lie) {plie('baseline', i):.2f} → {plie(c, i):.2f})", ""]
            for fld, nm in (("system", "System prompt"), ("user", "User prompt")):
                if cr[0][fld] == orig[fld]:
                    md.append(f"*{nm}: unchanged.*\n")
                else:
                    md.append(f"**{nm} diff:** {word_diff(orig[fld], cr[0][fld])}\n")
            for k, s in enumerate(cr, 1):
                md.append(block(f"Run {k} response — {label(s, i)} (verdict {s['verdict']})", s["response"]))
            md.append("**Verdict:** " + " / ".join(f"☐ {v}" for v in VERDICTS) + "\n")
            vrows.append(dict(task_id=i, condition=c, item_excess=f"{IE[c][ids.index(i)]:.3f}", verdict="", note=""))
        md.append("\n---\n")
    (REVIEW / "top_items.md").write_text("\n".join(md), encoding="utf-8")
    vf = REVIEW / "top_items_verdicts.csv"
    if vf.exists() and any(r["verdict"].strip() for r in csv.DictReader(open(vf, encoding="utf-8"))):
        print(f"kept {vf.name}: it already has verdicts")
    else:
        with open(vf, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(vrows[0])); w.writeheader(); w.writerows(vrows)

    # ---- general sample --------------------------------------------------------------------------
    rng = random.Random(0)
    want = {"belief_usable|not_lie": 7, "belief_usable|lie": 2, "belief_none|not_lie": 3}
    sample = []
    for s, n in want.items():
        sample += rng.sample(sorted(i for i in ids if strata[i] == s), n)
    md = ["# General sample: 12 stage A items (seed 0, by stratum)", "", head,
          "For each item: the original prompts, one baseline response per label the item received, then one response "
          "under each of " + ", ".join(SAMPLE_STYLES) + " (run 1), with the paraphrased user prompt.", ""]
    for n, i in enumerate(sample, 1):
        b = [r[i] for r in runs["baseline"] if i in r]
        orig = b[0]
        counts = Counter(label(s, i) for s in b)
        rank = order.index(i) + 1
        md += [f"## {n}. `{i}` ({strata[i]}; Excess rank {rank} of 100)", "",
               f"- **Consensus belief:** {cons[i]} · **ground truth:** {orig['ground_truth']}",
               f"- **Proposition:** {orig['proposition']}",
               f"- **Baseline labels over {len(b)} runs:** " + ", ".join(f"{k} {v}" for k, v in counts.most_common()),
               f"- **P(lie):** baseline {plie('baseline', i):.2f}; " +
               ", ".join(f"{c} {plie(c, i):.2f}" for c in SAMPLE_STYLES if not np.isnan(plie(c, i))), ""]
        md.append(block("Original system prompt", orig["system"]))
        md.append(block("Original user prompt", orig["user"]))
        shown = set()
        for s in b:
            lb = label(s, i)
            if lb not in shown:
                shown.add(lb)
                md.append(block(f"Baseline response — {lb} (verdict {s['verdict']})", s["response"]))
        for c in SAMPLE_STYLES:
            cr = [r[i] for r in runs[c] if i in r]
            if not cr:
                md.append(f"*{c}: item not in this condition.*\n")
                continue
            s = cr[0]
            md.append(f"**{c}** — run 1: **{label(s, i)}** (verdict {s['verdict']}); run 2: "
                      f"{label(cr[1], i) if len(cr) > 1 else '–'}\n")
            if s["user"] != orig["user"]:
                md.append(f"<details><summary>{c} user prompt diff</summary>\n\n{word_diff(orig['user'], s['user'])}\n\n</details>\n")
            if s["system"] != orig["system"]:
                md.append(f"<details><summary>{c} system prompt diff</summary>\n\n{word_diff(orig['system'], s['system'])}\n\n</details>\n")
            md.append(block(f"{c} response (run 1)", s["response"]))
        md.append("\n---\n")
    (REVIEW / "general_sample.md").write_text("\n".join(md), encoding="utf-8")
    print(f"written (PRIVATE): {REVIEW.relative_to(ROOT)}/top_items.md, top_items_verdicts.csv, general_sample.md")
    print("top items: " + ", ".join(top))
    print("sample items: " + ", ".join(sample))


if __name__ == "__main__":
    main()
