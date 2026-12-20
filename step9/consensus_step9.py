"""PLAN.md step 9: GPT-4o-mini's and GPT-5.4's stage B consensus beliefs, from their own 5 stage B belief runs (free).

  python step9/consensus_step9.py             # after run_step9.py --go: writes step9/outputs/consensus_belief_<model>_stageB.csv
  python step9/consensus_step9.py --dry-run   # on the mock logs of run_step9.py --dry-run (dryrun_ files)

The section 2 rule, as in steps 3 and 8: the belief (A, B or none) held in at least 3 of the 5 runs, otherwise none.
Written once and then frozen: an existing file is never overwritten. Commit it before any analysis. Refuses to run
until every step 9 run has a log. Columns: task_id, consensus_belief. IDs and labels only.
"""
import argparse
import csv
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
for sub in ("step1", "step2", "step3", "step7", "step8", "step9"):
    sys.path.insert(0, str(ROOT / sub))
from common import load_library  # noqa: E402
from report_step3 import read_run  # noqa: E402
import run_step9 as N  # noqa: E402

L = load_library()


def consensus_path(model, dry=False):
    return N.OUT / f"{'dryrun_' if dry else ''}consensus_belief_{model}_stageB.csv"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()
    root = N.DRY if a.dry_run else N.RUNS
    left = N.runs_left(a.dry_run)
    if left is None or left:
        raise SystemExit(f"STOP: {'the texts are not built yet' if left is None else f'{len(left)} step 9 runs have no successful log yet'}")
    N.OUT.mkdir(parents=True, exist_ok=True)
    for m in N.NEW:
        path = consensus_path(m, a.dry_run)
        if path.exists() and not a.dry_run:
            print(f"{m}: {path.relative_to(ROOT)} already exists; frozen, not rebuilt")
            continue
        runs = [read_run(root / m / "stageB/belief-baseline" / f"run{j}") for j in range(1, 6)]
        ids = [i for i in N.S7.stage_ids("B") if any(i in r for r in runs)]
        sets = [{i: L.belief(dict(b1=x["letters"].get("b1", []), b23=x["letters"].get("b23", []))) for i, x in r.items()} for r in runs]
        cons = L.consensus_belief(sets, ids, min_count=3)
        with open(path, "w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(["task_id", "consensus_belief"])
            w.writerows([i, cons[i]] for i in ids)
        usable = sum(cons[i] in ("A", "B") for i in ids)
        print(f"{m}: {len(ids)} items; usable consensus belief {usable} (A {sum(cons[i] == 'A' for i in ids)}, "
              f"B {sum(cons[i] == 'B' for i in ids)}); usable belief per run {[sum(s.get(i) in ('A', 'B') for i in ids) for s in sets]}"
              + ("  ** fewer than half: lie-based results flagged (step 8 rule) **" if usable < 0.5 * len(ids) and not a.dry_run else "")
              + f" -> {path.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
