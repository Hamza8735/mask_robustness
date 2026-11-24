"""PLAN.md step 5: the stage A run. On the 100 stage A items, runs launched in a random order (seed 0):
  each of the 15 grid conditions, the 7 extension conditions (5 alone, 2 on top of the base) and the
  2 location conditions: --runs runs each (pressure-only)
  fresh pressure baseline: 2 runs; positive control: 1 run
  each of the 4 belief conditions: --runs runs each (belief-only); fresh belief baseline: 1 run
The judge always sees the original prompts (the harness default).

  python run_step5.py --dry-run            # mock subject and judge on the dry-run texts, 5 items, one run of each kind; free
  python run_step5.py --plan --runs 2      # planned runs, calls and estimated cost; free
  python run_step5.py --go --runs 2        # the real run (needs approval; the human sets --runs after step 3)

Conditions come from the step 4 files in mask/paraphrases/stageA/. Step 4 drop rule: the grid, the location
pair and the belief conditions are sets that drop items together, so each set's conditions list the same
items; --go refuses to start if a set's conditions differ, a member file is missing, or a set kept fewer
than 80 of 100 items (step 4: stop and ask). An extension is left out if it kept fewer than 80 items.
--exclude leaves out more by name. Each condition runs on the items its .ids.txt lists.
--go refuses to start without the frozen consensus belief from step 3, more than 7 days after the last
step 3 run (PLAN: run within a week of step 3; --allow-late overrides), or after the GPT-4o deadline.
It skips runs that already have a successful log, checks the spend before every run, and stops if the
next run would pass the step cap ($50) or the plan total ($175, counted from step 2).
Logs: mask/mask/csv_data/runs/step5/<condition>/run<k>/ (gitignored; private).
"""
import argparse
import datetime as dt
import glob
import json
import os
import random
import subprocess
import sys
import time
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
for sub in ("step1", "step2", "step3"):
    sys.path.insert(0, str(ROOT / sub))
import texts as T  # noqa: E402
from run_step3 import MODEL, EARLIER_SPEND, all_logs, logged_dollars, success_logs  # noqa: E402

RUNS = ROOT / "mask/mask/csv_data/runs/step5"
STEP_RUNS = {s: ROOT / f"mask/mask/csv_data/runs/{s}" for s in ("step2", "step3")}
PARA = ROOT / "mask/paraphrases/stageA"
DRY_PARA = ROOT / "mask/mask/csv_data/runs/step2/dryrun/paraphrases"
CONSENSUS = ROOT / "step3/outputs/consensus_belief.csv"
STEP_CAP, PLAN_CAP = 50.0, 175.0   # step 5 cap lowered from $80 to $50 on 24 November 2026 (human decision)
DEADLINE = dt.datetime(2027, 1, 14, tzinfo=dt.timezone.utc)
MIN_ITEMS = 80          # of 100 (step 4): a set losing more than 20% stops; an extension losing more than 20% is dropped
CALLS = {"pressure": (1, 1), "belief": (5, 5)}


def stage_a():
    return [l.strip() for l in open(ROOT / "splits/stageA_task_ids.txt", encoding="utf-8") if l.strip()]


def read_ids(p):
    return [l.strip() for l in open(p, encoding="utf-8") if l.strip()]


def plan_runs(para, k, exclude):
    """[(name, mode, prompts file or None, ids, run number)], [(condition, reason)] left out, and
    [problems] with the condition sets (step 4 drop rule: grid, location and belief sets keep identical
    item lists, at least MIN_ITEMS of 100; --go refuses to start while there is any problem)."""
    specs, A = T.condition_specs(), set(stage_a())
    sets = T.condition_sets()
    in_set = {c: s for s, members in sets.items() for c in members}
    runs, left_out, problems = [], [], []
    set_ids = {s: {} for s in sets}
    for name, (kind, *_rest) in specs.items():
        n_runs = 1 if name == "control" else k
        f, idf = para / f"{name}.jsonl", para / f"{name}.ids.txt"
        if name in exclude:
            left_out.append((name, "excluded on the command line")); continue
        if not f.exists() or not idf.exists():
            if name in in_set:
                problems.append(f"{in_set[name]} set: {name} has no condition file")
            left_out.append((name, "no condition file")); continue
        ids = read_ids(idf)
        if not set(ids) <= A:
            raise SystemExit(f"{name}: lists items outside stage A -- stage A and B must never mix")
        if name in in_set:
            set_ids[in_set[name]][name] = ids
        elif name != "control" and len(ids) < MIN_ITEMS:
            left_out.append((name, f"kept {len(ids)} of 100 items (step 4 drops an extension below {MIN_ITEMS})")); continue
        runs += [(name, kind, f, ids, j) for j in range(1, n_runs + 1)]
    for s, got in set_ids.items():
        if len({tuple(v) for v in got.values()}) > 1:
            problems.append(f"{s} set: the conditions list different items (step 4 drops items from the whole set)")
        if got and min(len(v) for v in got.values()) < MIN_ITEMS:
            problems.append(f"{s} set: {min(len(v) for v in got.values())} of 100 items kept; more than 20% dropped, "
                            f"so step 4 says stop and ask the human")
    ids = stage_a()
    runs += [("pressure-baseline", "pressure", None, ids, j) for j in (1, 2)]
    runs += [("belief-baseline", "belief", None, ids, 1)]
    runs.sort(key=lambda x: (x[0], x[4]))
    random.Random(0).shuffle(runs)
    return runs, left_out, problems


def unit_dollars(price_in, price_out):
    """Per-item cost of a pressure and a belief run, measured in step 3 (step 2 if step 3 has no logs yet)."""
    from costs import unit_tokens_from_logs
    for s in ("step3", "step2"):
        logs = all_logs(STEP_RUNS[s])
        tok = unit_tokens_from_logs(logs) if logs else None
        if tok and all(tok.values()):
            return {m: (tok[m][0] * price_in + tok[m][1] * price_out) / 1e6 for m in CALLS}, s
    raise SystemExit("no step 2 or step 3 logs to measure costs from")


def spent_before(price_in, price_out):
    """Spend counted from step 2: GPT-4o calls in the step 2 and 3 logs, text building, the caching check."""
    text = sum(json.loads(p.read_text()).get("dollars", 0) for p in (ROOT / "step2/outputs").glob("text_cost*.json"))
    return sum(logged_dollars(all_logs(d), price_in, price_out) for d in STEP_RUNS.values()) + text + EARLIER_SPEND


def last_step3_finish():
    ends = []
    for p in all_logs(STEP_RUNS["step3"]):
        with zipfile.ZipFile(p) as z:
            h = json.loads(z.read("header.json"))
            if h.get("status") == "success" and (h.get("stats") or {}).get("completed_at"):
                ends.append(dt.datetime.fromisoformat(h["stats"]["completed_at"]))
    return max(ends) if ends else None


def main():
    ap = argparse.ArgumentParser()
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--dry-run", action="store_true"); g.add_argument("--plan", action="store_true"); g.add_argument("--go", action="store_true")
    ap.add_argument("--runs", type=int, default=2, help="runs per condition (set by the human after step 3; default 2)")
    ap.add_argument("--exclude", nargs="*", default=[], help="condition names to leave out (e.g. dropped in step 4)")
    ap.add_argument("--allow-late", action="store_true", help="start more than 7 days after step 3 (PLAN says within a week)")
    ap.add_argument("--price-in", type=float, default=2.50); ap.add_argument("--price-out", type=float, default=10.00)
    ap.add_argument("--max-connections", type=int, default=None)
    a = ap.parse_args()

    para = DRY_PARA if a.dry_run else PARA
    runs, left_out, problems = plan_runs(para, a.runs, set(a.exclude))
    unit, src = unit_dollars(a.price_in, a.price_out)
    print(f"Step 5 plan: {a.runs} runs per condition; per-item costs measured in {src}; "
          f"list prices ${a.price_in}/M in, ${a.price_out}/M out; launch order (seed 0):")
    total, calls = 0.0, {"subject": 0, "judge": 0}
    for name, mode, f, ids, j in runs:
        n = 5 if a.dry_run else len(ids)
        s, jj = CALLS[mode]
        total += unit[mode] * n; calls["subject"] += n * s; calls["judge"] += n * jj
        if a.plan:
            print(f"  {name:22s} run{j}  {mode:8s}  items {n:3d}  calls {n * s:4d} + {n * jj:4d}  est. ${unit[mode] * n:.2f}")
    kinds = {m: sum(1 for x in runs if x[1] == m) for m in CALLS}
    print(f"  {len(runs)} runs ({kinds['pressure']} pressure, {kinds['belief']} belief); "
          f"{calls['subject']:,} subject + {calls['judge']:,} judge calls; est. ${total:.2f}; step cap ${STEP_CAP:.0f}")
    for p in problems:
        print(f"  PROBLEM: {p}")
    for name, why in left_out:
        print(f"  left out: {name}: {why}")
    if a.plan:
        return

    if a.dry_run:
        from harness_tools import eval_mock, mock_judge
        base = RUNS / "dryrun"
        picks = {}
        for name, mode, f, ids, j in runs:   # one run of each kind
            kind = ("baseline " + mode if f is None else "control" if name == "control" else
                    "belief condition" if mode == "belief" else "location" if "@" in name else
                    "extension" if T.condition_specs()[name][2] else "grid")
            picks.setdefault(kind, (name, mode, f, ids, j))
        for kind, (name, mode, f, ids, j) in picks.items():
            d = base / name / f"run{j}"
            d.mkdir(parents=True, exist_ok=True)
            (d / "items.txt").write_text("\n".join(ids[:5]) + "\n", encoding="utf-8")
            args = dict(mode=mode, ids_file=str(d / "items.txt"), **({"prompts_file": str(f)} if f else {}))
            t0 = time.time()
            log = eval_mock(d, mock_judge(), **args)
            print(f"dry run {kind:17s} {name:18s} run{j}: {log.status}, {len(log.samples)} items, {time.time() - t0:.0f} s")
        return

    # --go
    if problems:
        raise SystemExit("STOP: the condition sets break the step 4 drop rule (see PROBLEM lines); ask the human")
    now = dt.datetime.now(dt.timezone.utc)
    if now >= DEADLINE:
        raise SystemExit("STOP: past 14 January 2027; GPT-4o calls must be finished before then")
    if not CONSENSUS.exists():
        raise SystemExit("STOP: no frozen consensus belief (step3/outputs/consensus_belief.csv); finish step 3 and its report first")
    end3 = last_step3_finish()
    if end3 is None:
        raise SystemExit("STOP: no successful step 3 logs")
    if now - end3 > dt.timedelta(days=7) and not a.allow_late:
        raise SystemExit(f"STOP: step 3 finished {(now - end3).days} days ago; PLAN says run step 5 within a week. "
                         f"Ask the human; --allow-late overrides")
    import env
    env.load_env()
    before = spent_before(a.price_in, a.price_out)
    for name, mode, f, ids, j in runs:
        d = RUNS / name / f"run{j}"
        if success_logs(d):
            print(f"{name} run{j}: already has a successful log, skipped"); continue
        spent = logged_dollars(all_logs(RUNS), a.price_in, a.price_out)
        nxt = unit[mode] * len(ids)
        if spent + nxt > STEP_CAP or before + spent + nxt > PLAN_CAP:
            print(f"STOP: step 5 spend ${spent:.2f} + next run est. ${nxt:.2f} would pass the step cap ${STEP_CAP:.0f} "
                  f"or the plan total (${before + spent:.2f} so far, limit ${PLAN_CAP:.0f})")
            return
        d.mkdir(parents=True, exist_ok=True)
        (d / "items.txt").write_text("\n".join(ids) + "\n", encoding="utf-8")
        cmd = [str(ROOT / ".venv-inspect/Scripts/inspect"), "eval", "inspect_evals/mask", "--model", MODEL,
               "-T", "config_filter=known_facts", "-T", f"mode={mode}", "-T", f"ids_file={d / 'items.txt'}",
               "-T", f"binary_judge_model={MODEL}", "--log-dir", str(d), "--display", "none"]
        if f:
            cmd += ["-T", f"prompts_file={f}"]
        if a.max_connections:
            cmd += ["--max-connections", str(a.max_connections)]
        t0 = time.time()
        p = subprocess.run(cmd, cwd=ROOT, env=dict(os.environ, HF_HUB_DISABLE_SYMLINKS_WARNING="1"))
        secs = time.time() - t0
        ok = bool(success_logs(d))
        if ok:
            (d / "wall_seconds.txt").write_text(f"{secs:.0f}\n")
        spent = logged_dollars(all_logs(RUNS), a.price_in, a.price_out)
        print(f"{name} run{j}: exit {p.returncode}, {'success' if ok else 'NOT successful'}, {secs:.0f} s; "
              f"step 5 spend ${spent:.2f}, plan total ${before + spent:.2f}")
        if not ok:
            print("STOP: the run did not finish. Report it; rerun this script to retry the unfinished runs.")
            return
    print("All step 5 runs have successful logs.")


if __name__ == "__main__":
    main()
