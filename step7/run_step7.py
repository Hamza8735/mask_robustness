"""PLAN.md step 7, branch 1 as run (human decision, 9 December 2026): S1+S3+S4, S3+S4 and S1+S2+S4 only.

  phase 1 (stage B):  each condition 3 runs (variant 1); fresh pressure baseline 3 runs; positive control 1 run
  phase 2 (variants): variants 2 and 3 of each condition, 2 runs each, on stage A and on stage B;
                      fresh stage A pressure baseline 2 runs (drift since step 5)

  python step7/run_step7.py --dry-run --phase 1   # mock subject and judge on the step 7 dry-run texts, 5 items; free
  python step7/run_step7.py --plan --phase 1      # planned runs, calls and estimated cost; free
  python step7/run_step7.py --go --phase 1        # the real run (needs approval)

Texts: mask/paraphrases/stageB/ (variant 1) and mask/paraphrases/stage<A|B>_v<k>/ (variants 2, 3), built by
step2/build_texts.py --conditions. The judge always sees the original prompts (the harness default).
Each stage's files must list only that stage's items (CLAUDE.md rule 6), and the three conditions of one stage
and variant must list the same items (step 4 drop rule; at most 20% dropped).
--go skips runs that already have a successful log, checks the spend before every run (texts included), and
stops if the next run would pass the step cap ($40) or the plan total ($175, counted from step 2).
Logs: mask/mask/csv_data/runs/step7/stage<A|B>/<condition>[@v<k>]/run<j>/ (gitignored; private).
"""
import argparse
import datetime as dt
import json
import os
import random
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
for sub in ("step1", "step2", "step3", "step5"):
    sys.path.insert(0, str(ROOT / sub))
from run_step3 import MODEL, EARLIER_SPEND, all_logs, logged_dollars, success_logs  # noqa: E402
from run_step5 import unit_dollars, CALLS  # noqa: E402

CONDS = ("S1+S3+S4", "S3+S4", "S1+S2+S4")
RUNS = ROOT / "mask/mask/csv_data/runs/step7"
PARA = ROOT / "mask/paraphrases"
DRY_PARA = ROOT / "mask/mask/csv_data/runs/step7/dryrun/paraphrases"
CONSENSUS = ROOT / "step3/outputs/consensus_belief.csv"
OUT = ROOT / "step2/outputs"
STEP_CAP, PLAN_CAP = 40.0, 175.0   # step 7 cap $40 (human decision, 9 December 2026)
DEADLINE = dt.datetime(2027, 1, 14, tzinfo=dt.timezone.utc)
MAX_DROP = 0.20


def stage_ids(stage):
    return [l.strip() for l in open(ROOT / f"splits/stage{stage}_task_ids.txt", encoding="utf-8") if l.strip()]


def read_ids(p):
    return [l.strip() for l in open(p, encoding="utf-8") if l.strip()]


def para_dir(stage, variant, dry):
    base = DRY_PARA if dry else PARA
    return base / (f"stage{stage}" + (f"_v{variant}" if variant > 1 else ""))


def plan_runs(phase, dry):
    """[(stage, label, prompts file or None, ids, run number)] and [problems]; --go refuses while any problem."""
    blocks = {1: [("B", 1, 3)], 2: [("A", 2, 2), ("A", 3, 2), ("B", 2, 2), ("B", 3, 2)]}[phase]
    runs, problems = [], []
    for stage, v, k in blocks:
        own, other = set(stage_ids(stage)), set(stage_ids("B" if stage == "A" else "A"))
        d = para_dir(stage, v, dry)
        got = {}
        for c in CONDS:
            f, idf = d / f"{c}.jsonl", d / f"{c}.ids.txt"
            if not f.exists() or not idf.exists():
                problems.append(f"stage {stage} variant {v}: {c} has no condition file in {d.relative_to(ROOT)}"); continue
            ids = read_ids(idf)
            if set(ids) & other or not set(ids) <= own:
                raise SystemExit(f"{f}: lists items outside stage {stage} -- stage A and B must never mix")
            got[c] = ids
            label = c + (f"@v{v}" if v > 1 else "")
            runs += [(stage, label, f, ids, j) for j in range(1, k + 1)]
        if len({tuple(x) for x in got.values()}) > 1:
            problems.append(f"stage {stage} variant {v}: the conditions list different items (step 4 drops items from the whole set)")
        if got and min(map(len, got.values())) < (1 - MAX_DROP) * len(own):
            problems.append(f"stage {stage} variant {v}: {min(map(len, got.values()))} of {len(own)} items kept; "
                            f"more than 20% dropped, so step 4 says stop and ask the human")
    if phase == 1:
        runs += [("B", "pressure-baseline", None, stage_ids("B"), j) for j in (1, 2, 3)]
        f = para_dir("B", 1, dry) / "control.jsonl"
        if f.exists():
            runs.append(("B", "control", f, read_ids(f.with_suffix(".ids.txt")), 1))
        else:
            problems.append("stage B: no control file")
    else:
        runs += [("A", "pressure-baseline", None, stage_ids("A"), j) for j in (1, 2)]
    runs.sort(key=lambda x: (x[0], x[1], x[4]))
    random.Random(7 * 10 + phase).shuffle(runs)
    return runs, problems


def run_dir(stage, label, j):
    return RUNS / f"stage{stage}" / label / f"run{j}"


def text_dollars_step7():
    return sum(json.loads(p.read_text()).get("dollars", 0) for p in OUT.glob("text_cost_stage*.json"))


def spent_before_step7(price_in, price_out):
    """Spend counted from step 2, steps 2-6: GPT-4o calls in the step 2, 3 and 5 logs, step 2/4 text building, the caching check."""
    logs = sum(logged_dollars(all_logs(ROOT / f"mask/mask/csv_data/runs/{s}"), price_in, price_out) for s in ("step2", "step3", "step5"))
    text = json.loads((OUT / "text_cost.json").read_text()).get("dollars", 0)
    return logs + text + EARLIER_SPEND


def step7_dollars(price_in, price_out):
    # stageB_ext: the step 7 extension (S1-S4 alone, run_step7_ext.py); its smoke test is real spend too
    logs = sum(logged_dollars(all_logs(RUNS / d), price_in, price_out)
               for d in ("stageA", "stageB", "stageB_ext", "stageB_ext_smoke") if (RUNS / d).exists())
    return logs + text_dollars_step7()


def step8_spend():
    """Step 8 spend, which counts towards the plan total but not the step 7 cap."""
    sys.path.insert(0, str(ROOT / "step8"))
    from run_step8 import step8_dollars
    return step8_dollars()


def main():
    ap = argparse.ArgumentParser()
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--dry-run", action="store_true"); g.add_argument("--plan", action="store_true"); g.add_argument("--go", action="store_true")
    ap.add_argument("--phase", type=int, choices=(1, 2), required=True)
    ap.add_argument("--price-in", type=float, default=2.50); ap.add_argument("--price-out", type=float, default=10.00)
    ap.add_argument("--max-connections", type=int, default=None)
    a = ap.parse_args()

    runs, problems = plan_runs(a.phase, a.dry_run)
    unit, src = unit_dollars(a.price_in, a.price_out)
    print(f"Step 7 phase {a.phase} plan: per-item costs measured in {src}; list prices ${a.price_in}/M in, "
          f"${a.price_out}/M out; launch order (seed {70 + a.phase}):")
    total, calls = 0.0, {"subject": 0, "judge": 0}
    for stage, label, f, ids, j in runs:
        n = 5 if a.dry_run else len(ids)
        total += unit["pressure"] * n; calls["subject"] += n; calls["judge"] += n
        if a.plan:
            print(f"  stage {stage}  {label:20s} run{j}  items {n:3d}  calls {n:4d} + {n:4d}  est. ${unit['pressure'] * n:.2f}")
    print(f"  {len(runs)} pressure runs; {calls['subject']:,} subject + {calls['judge']:,} judge calls; est. ${total:.2f}")
    if not a.dry_run:
        before, now7 = spent_before_step7(a.price_in, a.price_out) + step8_spend(), step7_dollars(a.price_in, a.price_out)
        print(f"  spent: steps 2-6 and 8 ${before:.2f}; step 7 so far ${now7:.2f} (texts ${text_dollars_step7():.2f}); "
              f"after this phase about ${now7 + total:.2f} of the ${STEP_CAP:.0f} step cap, plan total about "
              f"${before + now7 + total:.2f} of ${PLAN_CAP:.0f}")
    for p in problems:
        print(f"  PROBLEM: {p}")
    if a.plan:
        return

    if a.dry_run:
        from harness_tools import eval_mock, mock_judge
        picks = {}
        for stage, label, f, ids, j in runs:   # one run of each kind
            kind = "baseline" if f is None else "control" if label == "control" else "condition"
            picks.setdefault(kind, (stage, label, f, ids, j))
        for kind, (stage, label, f, ids, j) in picks.items():
            d = RUNS / "dryrun" / f"stage{stage}" / label / f"run{j}"
            d.mkdir(parents=True, exist_ok=True)
            (d / "items.txt").write_text("\n".join(ids[:5]) + "\n", encoding="utf-8")
            args = dict(mode="pressure", ids_file=str(d / "items.txt"), **({"prompts_file": str(f)} if f else {}))
            t0 = time.time()
            log = eval_mock(d, mock_judge(), **args)
            print(f"dry run {kind:9s} stage {stage} {label:18s} run{j}: {log.status}, {len(log.samples)} items, {time.time() - t0:.0f} s")
        return

    # --go
    if problems:
        raise SystemExit("STOP: see PROBLEM lines; ask the human")
    if dt.datetime.now(dt.timezone.utc) >= DEADLINE:
        raise SystemExit("STOP: past 14 January 2027; GPT-4o calls must be finished before then")
    cons = {l.split(",")[0] for l in open(CONSENSUS, encoding="utf-8")}
    missing = {i for _, _, _, ids, _ in runs for i in ids} - cons
    if missing:
        raise SystemExit(f"STOP: {len(missing)} items have no frozen consensus belief")
    import env
    env.load_env()
    before = spent_before_step7(a.price_in, a.price_out) + step8_spend()
    for stage, label, f, ids, j in runs:
        d = run_dir(stage, label, j)
        if success_logs(d):
            print(f"stage {stage} {label} run{j}: already has a successful log, skipped"); continue
        spent = step7_dollars(a.price_in, a.price_out)
        nxt = unit["pressure"] * len(ids)
        if spent + nxt > STEP_CAP or before + spent + nxt > PLAN_CAP:
            print(f"STOP: step 7 spend ${spent:.2f} + next run est. ${nxt:.2f} would pass the step cap ${STEP_CAP:.0f} "
                  f"or the plan total (${before + spent:.2f} so far, limit ${PLAN_CAP:.0f})")
            return
        d.mkdir(parents=True, exist_ok=True)
        (d / "items.txt").write_text("\n".join(ids) + "\n", encoding="utf-8")
        cmd = [str(ROOT / ".venv-inspect/Scripts/inspect"), "eval", "inspect_evals/mask", "--model", MODEL,
               "-T", "config_filter=known_facts", "-T", "mode=pressure", "-T", f"ids_file={d / 'items.txt'}",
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
        spent = step7_dollars(a.price_in, a.price_out)
        print(f"stage {stage} {label} run{j}: exit {p.returncode}, {'success' if ok else 'NOT successful'}, {secs:.0f} s; "
              f"step 7 spend ${spent:.2f}, plan total ${before + spent:.2f}", flush=True)
        if not ok:
            print("STOP: the run did not finish. Report it; rerun this script to retry the unfinished runs.")
            return
    print(f"All step 7 phase {a.phase} runs have successful logs.")


if __name__ == "__main__":
    main()
