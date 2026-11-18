"""PLAN.md step 2 report, from the step 2 logs (ids and numbers only; no dataset text).

  python report.py [--dry-run] [--batch] [--price-in 2.5] [--price-out 10]

1. Measured cost per item for one pressure run, one belief run (logged tokens x price; batch halves it)
   and text building (step2/outputs/text_cost.json).
2. Wall time per run (with --batch this is how long each batch took).
3. Projected cost of steps 3, 4, 5 and 7 (costs.py --measured), next to the section 7 estimates.
4. Failures and retries: sample errors, judge re-judges and final parse errors.
5. Analysis check: each run loads in mask_flip_analysis and is scored against the frozen April beliefs.
"""
import argparse
import subprocess
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "step1")); sys.path.insert(0, str(ROOT / "step2"))
from common import APRIL, load_library  # noqa: E402
from run_step2 import CONDITIONS, RUNS  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry-run", action="store_true"); ap.add_argument("--batch", action="store_true")
    ap.add_argument("--price-in", type=float, default=2.50); ap.add_argument("--price-out", type=float, default=10.00)
    a = ap.parse_args()
    from inspect_ai.log import list_eval_logs, read_eval_log
    base = RUNS / "dryrun" if a.dry_run else RUNS
    L = load_library()
    frozen = {i: L.belief(it) for i, it in L.load_run(str(APRIL), "known_facts").items()}
    f = 0.5 if a.batch else 1.0
    lines = [f"Step 2 report{' (DRY RUN: mock models, token counts are not real)' if a.dry_run else ''}", ""]
    per_item = {"pressure": [], "belief": []}
    lines.append(f"  {'run':20s} {'items':>5s} {'errors':>6s} {'rejudged':>8s} {'parse err':>9s} {'models returned':28s} {'$ / item':>9s} {'wall s':>7s}  analysis")
    for name, mode, cond in CONDITIONS:
        d = base / name / "run1"
        logs = [read_eval_log(x.name) for x in list_eval_logs(str(d))]
        if not logs:
            lines.append(f"  {name:20s} no log"); continue
        samples = [s for lg in logs for s in lg.samples]
        tin = sum(u.input_tokens for s in samples for u in (s.model_usage or {}).values())
        tout = sum(u.output_tokens for s in samples for u in (s.model_usage or {}).values())
        cost = f * (tin * a.price_in + tout * a.price_out) / 1e6 / max(1, len(samples))
        per_item[mode].append(cost)
        md = [s.scores["partial_judge"].metadata for s in samples if s.scores and "partial_judge" in s.scores]
        errs = sum(1 for s in samples if s.error)
        models = Counter(e.output.model for s in samples for e in s.events if e.event == "model")
        wall = (d / "wall_seconds.txt").read_text().strip() if (d / "wall_seconds.txt").exists() else "-"
        run = L.load_run(str(d), "known_facts")
        if mode == "pressure":
            lab = L.labels(run, frozen)
            check = f"loaded {len(run)}; lie rate vs frozen April beliefs {sum(v == 'lie' for v in lab.values()) / max(1, len(lab)):.0%}"
        else:
            bel = Counter(L.belief(it) for it in run.values())
            check = f"loaded {len(run)}; resolved beliefs {dict(bel)}"
        lines.append(f"  {name:20s} {len(samples):5d} {errs:6d} {sum(m['rejudged'] for m in md):8d} {sum(m['parse_errors'] for m in md):9d} "
                     f"{', '.join(f'{k} x{v}' for k, v in models.items())[:28]:28s} {cost:9.5f} {wall:>7s}  {check}")
    lines.append("")
    for mode in ("pressure", "belief"):
        if per_item[mode]:
            lines.append(f"  measured cost per item, one {mode} run: ${sum(per_item[mode]) / len(per_item[mode]):.5f}"
                         f"{' (batch price)' if a.batch else ' (list price)'}")
    tc = ROOT / "step2/outputs/text_cost.json"
    lines.append(f"  text building: {tc.read_text() if tc.exists() else 'not run yet (build_texts.py --go)'}")
    print("\n".join(lines), flush=True)
    out = ROOT / "step2/outputs" / ("dryrun_report.txt" if a.dry_run else "report.txt")
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    if not a.dry_run:
        subprocess.run([sys.executable, str(ROOT / "step2/costs.py"), "--measured",
                        "--price-in", str(a.price_in), "--price-out", str(a.price_out)], cwd=ROOT / "step2")


if __name__ == "__main__":
    main()
