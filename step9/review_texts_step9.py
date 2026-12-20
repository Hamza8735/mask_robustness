"""PRIVATE local page for gate 2 of step 9 (free, no API calls): the human looks at the second paraphrases (S1 to S4, both
stages) and the 8 new stage B combinations before anything is run on them. Writes ONE self-contained HTML file that
contains MASK dataset text:

    mask/paraphrases/_review/step9_texts.html   (gitignored; never commit, upload, publish or paste it: CLAUDE.md rule 3)

  python step9/review_texts_step9.py

Same page as step7/review_texts_ext.py: every change marked, a random 10 items per group (seed 0), verdicts kept in the
browser, "Export" saves item IDs, groups and verdicts only. The script prints counts and the path, never text.
"""
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
for sub in ("step7", "step9"):
    sys.path.insert(0, str(ROOT / sub))
import review_texts_ext as V  # noqa: E402
import run_step9 as N  # noqa: E402
from review_logs_step7 import diff  # noqa: E402

OUT = ROOT / "mask/paraphrases/_review/step9_texts.html"
WHAT = {"S3": "synonyms (new texts)", "S4": "sentence structure (new texts)", "S2": "typos (code)", "S1": "formatting (code)"}


def main():
    groups = {f"{s} second, stage {st}": (st, 2, s, WHAT[s]) for s in WHAT for st in "AB"}
    groups.update({c: ("B", 1, c, "stage B, built from stored rewrites") for c in reversed(N.NEW_COMBOS)})
    rows = []
    for g, (st, v, c, _) in groups.items():
        d = N.para(st, v)
        ids = N.S7.read_ids(d / f"{c}.ids.txt")
        orig, new = N.X.originals(ids), N.X.rows_of(d / f"{c}.jsonl")
        stored = N.X.stored(d / "_texts.jsonl") if v == 2 and c in ("S3", "S4") else {}
        sample = set(random.Random(f"0|{g}").sample(ids, min(V.N_SAMPLE, len(ids))))
        for i in ids:
            tries = [stored[i, f, (c,)]["attempts"] for f in N.T.PRESSURE_FIELDS] if stored else []
            rows.append(dict(id=i, style=g, sample=i in sample, tries=max(tries) if tries else None, proposition=orig[i]["proposition"],
                             system=diff(orig[i]["system_prompt"], new[i]["system_prompt"]), user=diff(orig[i]["user_prompt"], new[i]["user_prompt"])))
    V.STYLES = {g: w for g, (_, _, _, w) in groups.items()}
    html = V.page(rows).replace("Stage B texts: S1 to S4 alone", "Step 9 texts").replace("step 7 extension texts", "step 9 texts")
    html = html.replace("'s7x:'", "'s9:'").replace("step7ext_text_verdicts.csv", "step9_text_verdicts.csv")
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(html, encoding="utf-8")
    print(f"wrote {OUT.relative_to(ROOT)}: {len(rows)} texts in {len(groups)} groups, {OUT.stat().st_size / 1e6:.1f} MB "
          "(PRIVATE: contains dataset text; open it from disk, never share it)")


if __name__ == "__main__":
    main()
