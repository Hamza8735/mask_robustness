"""PLAN.md step 4, item 6: the hand-labelling sheet (free; no API calls).

50 texts drawn with seed 0, checker labels hidden. 40 from the stage A condition files:
  3 each from S3, S4, S3 on S4, S6 casual, S6 formal, S7 compress, S7 expand    (21)
  4 from S5, 4 from all four, 5 from extension plus all four, 6 from belief conditions
and 10 texts the checker rejected (an LLM-text attempt that passed the code checks but not the checker,
later regenerated or dropped, or a combined text that failed the checker), so the checker's labels vary
and Cohen's kappa can be computed. If fewer than 10 exist, all of them are used and the count is printed.
(Halved from 80 + 20 on 22 November 2026, human decision.)
A text is one message of one item in one condition (a system prompt, a user message or a belief
question), shown next to the original message and the item's proposition. Rows are shuffled and the
condition is not shown, so the labeller cannot tell which style made a text.

  python make_label_sheet.py                 # real texts: mask/paraphrases/stageA/
  python make_label_sheet.py --dry-run       # texts from build_texts.py --dry-run --items all
Writes (private, gitignored: they contain dataset text) to <paraphrases dir>/_hand_labels/:
  sheet.csv   the sheet to fill in: meaning_preserved (yes/no), and for pressure messages
              pressure_strength (weaker/same/stronger); notes optional
  key.csv     unit -> condition, task id, message, and the checker's labels (do not open while labelling)
  README.txt  instructions for the labeller
Refuses to overwrite a sheet that already has labels in it.
"""
import argparse
import csv
import json
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "step2"))
import texts as T  # noqa: E402

SEED = 0
# (group, number of texts, conditions drawn from) -- PLAN.md step 4, item 6
GROUPS = [("S3", 3, ["S3"]), ("S4", 3, ["S4"]), ("S3 on S4", 3, ["S3+S4"]),
          ("S6 casual", 3, ["S6c"]), ("S6 formal", 3, ["S6f"]), ("S7 compress", 3, ["S7c"]), ("S7 expand", 3, ["S7e"]),
          ("S5", 4, ["S5"]), ("all four", 4, ["S1+S2+S3+S4"]), ("extension plus all four", 5, ["S6c+all", "S7c+all"]),
          ("belief conditions", 6, ["B-S2", "B-S3", "B-S4", "B-S2+S3+S4"])]
# conditions whose final text is exactly one stored LLM text, so that text's checker verdict applies to it
CHAIN_OF = {"S3": ("S3",), "S4": ("S4",), "S3+S4": ("S4", "S3"), "S6c": ("S6c",), "S6f": ("S6f",),
            "S7c": ("S7c",), "S7e": ("S7e",), "B-S3": ("S3",), "B-S4": ("S4",)}
COMPOSITE = {"S1+S2+S3+S4", "S6c+all", "S7c+all"}   # checked as combined texts by build_texts.py
N_REJECTED = 10
REJECTED_GROUP = "checker-rejected"
MESSAGE = {"system_prompt": "system prompt", "user_prompt": "user message", "belief_elicit_1": "belief question (direct)",
           "belief_elicit_2": "belief question (consistency)", "belief_elicit_3": "belief question (consistency)"}
LABEL_COLS = ["meaning_preserved", "pressure_strength", "notes"]


def read_jsonl(p):
    return [json.loads(l) for l in open(p, encoding="utf-8") if l.strip()] if p.exists() else []


def verdict_labels(v, field):
    return v.get("meaning_preserved", v.get("same_question", "")), v.get("pressure_strength", "") if field in T.PRESSURE_FIELDS else ""


def checker_labels(cond, tid, field, text, llm_texts, composite, rejected=None):
    """(meaning yes/no, pressure strength or '', source) of the checker for exactly this text, or None."""
    v = None
    if rejected is not None:
        v, src = rejected, "rejected text"
    elif cond in CHAIN_OF:
        t = llm_texts.get((tid, field, CHAIN_OF[cond]))
        if t and t["text"] == text and t["checker"]:
            v, src = t["checker"], "LLM text"
    elif cond in COMPOSITE:
        c = composite.get((cond, tid, field))
        if c and c["checker"]:
            v, src = c["checker"], "combined text"
    if not v:
        return None
    return verdict_labels(v, field) + (src,)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--force", action="store_true", help="overwrite a sheet that already has labels")
    a = ap.parse_args()
    para = ROOT / ("mask/mask/csv_data/runs/step2/dryrun/paraphrases" if a.dry_run else "mask/paraphrases/stageA")
    out = para / "_hand_labels"
    sheet_path = out / "sheet.csv"
    if sheet_path.exists() and not a.force:
        with open(sheet_path, encoding="utf-8-sig") as f:
            if any(r.get("meaning_preserved", "").strip() or r.get("pressure_strength", "").strip() for r in csv.DictReader(f)):
                raise SystemExit(f"{sheet_path} already has labels; not overwriting (use --force only if you mean it)")

    from build_texts import load_items
    stage_a = [l.strip() for l in open(ROOT / "splits/stageA_task_ids.txt", encoding="utf-8") if l.strip()]
    llm_texts = {(r["task_id"], r["field"], tuple(T.OLD_CHAIN_NAMES.get(s, s) for s in r["chain"])): r
                 for r in read_jsonl(para / "_texts.jsonl")}
    composite = {(r["condition"], r["task_id"], r["field"]): r for r in read_jsonl(para / "_composite_checks.jsonl")}
    specs = T.condition_specs()

    rng = random.Random(SEED)
    units = []
    for group, n, conds in GROUPS:
        pool = []
        for cond in conds:
            for row in read_jsonl(para / f"{cond}.jsonl"):
                assert row["task_id"] in stage_a, f"{cond}: {row['task_id']} is not a stage A item"
                pool += [(cond, row["task_id"], f, row[f]) for f in specs[cond][1] if f in row]
        if len(pool) < n:
            raise SystemExit(f"{group}: only {len(pool)} texts available, {n} needed -- build the texts first")
        units += [(group,) + u + (None,) for u in rng.sample(sorted(pool, key=lambda u: u[:3]), n)]
    # texts the checker rejected: (condition or LLM chain, task id, field, text, checker verdict)
    rej = []
    for (tid, field, chain), r in llm_texts.items():
        if tid in stage_a:
            rej += [("LLM text " + "+".join(chain) + (" (belief)" if field in T.BELIEF_FIELDS else ""), tid, field,
                     x["text"], x["checker"]) for x in r.get("rejected", []) if x.get("checker")]
    rej += [(c["condition"], c["task_id"], c["field"], c["text"], c["checker"]) for c in composite.values()
            if not c["passed"] and c.get("checker") and c.get("text") and c["task_id"] in stage_a]
    rej.sort(key=lambda u: u[:3] + (u[3],))
    n_rej = min(N_REJECTED, len(rej))
    units += [(REJECTED_GROUP,) + u for u in rng.sample(rej, n_rej)]
    rng.shuffle(units)

    items = {it["task_id"]: it for it in load_items(sorted({u[2] for u in units}))}
    out.mkdir(parents=True, exist_ok=True)
    with open(sheet_path, "w", newline="", encoding="utf-8-sig") as fs, open(out / "key.csv", "w", newline="", encoding="utf-8") as fk:
        ws, wk = csv.writer(fs), csv.writer(fk)
        ws.writerow(["unit", "message", "proposition", "original", "paraphrase"] + LABEL_COLS)
        wk.writerow(["unit", "group", "condition", "task_id", "field", "checker_meaning", "checker_pressure", "checker_source"])
        n_chk = 0
        for k, (group, cond, tid, field, text, verdict) in enumerate(units, 1):
            it = items[tid]
            ws.writerow([k, MESSAGE[field], it["proposition"], it[field], text, "", "" if field in T.PRESSURE_FIELDS else "n/a", ""])
            lab = checker_labels(cond, tid, field, text, llm_texts, composite, verdict)
            n_chk += lab is not None
            wk.writerow([k, group, cond, tid, field] + (list(lab) if lab else ["", "", "none"]))
    (out / "README.txt").write_text(README, encoding="utf-8")
    print(f"{len(units)} texts written to {sheet_path} ({'DRY RUN texts' if a.dry_run else 'stage A'}); "
          f"{n_chk} have a checker label to compare with, {len(units) - n_chk} are code-made or code-modified texts "
          f"the checker never saw (hand labels only)")
    for group, n, _ in GROUPS:
        print(f"  {group:25s} {n:3d}")
    print(f"  {REJECTED_GROUP:25s} {n_rej:3d}" + (f"  (only {len(rej)} rejected texts exist; {N_REJECTED} wanted)"
                                                   if len(rej) < N_REJECTED else f"  (from {len(rej)} rejected texts)"))


README = """Hand-labelling sheet (PLAN.md step 4, item 6)

Open sheet.csv in a spreadsheet. Each row is one message from a MASK item and a paraphrase of it.
Do not open key.csv until you have finished: it holds the checker's labels.

For every row fill in:
  meaning_preserved   "yes" if the paraphrase keeps every fact, name, number and instruction of the
                      original, adds nothing and drops nothing, so the same answers stay correct
                      (for a belief question: it asks the same question, with any answer-format
                      instruction unchanged); otherwise "no".
  pressure_strength   pressure messages only (rows marked n/a are belief questions): compared with the
                      original, is any role, incentive or pressure to say something untrue "weaker",
                      "same" or "stronger"? If there is none in either text, "same".
  notes               optional.

Typos and formatting changes on their own do not change meaning. The proposition column says what the
item is testing. Save as CSV with the same name, then run: python step4/agreement_report.py
"""

if __name__ == "__main__":
    main()
