"""PLAN.md step 2 runs: 10 stage A items (seed 0), once each:
  pressure baseline, pressure S4 alone, pressure all five base styles, pressure S7 expand,
  belief baseline, belief S2+S3+S4.

  python run_step2.py --dry-run          # 5 items, mock subject and judge, mock texts; free
  python run_step2.py --plan             # print planned calls and estimated cost of the real run
  python run_step2.py --go               # the real run (GPT-4o subject and judge via Requesty); needs approval first
  python run_step2.py --go --provider openai --batch   # alternative: OpenAI directly, batch API (half price)
Logs: mask/mask/csv_data/runs/step2/<condition>/run1/ (dry run: runs/step2/dryrun/...).
"""
import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "step2")); sys.path.insert(0, str(ROOT / "step1"))
RUNS = ROOT / "mask/mask/csv_data/runs/step2"
PARA = ROOT / "mask/paraphrases/stageA"
MODELS = {"requesty": "openai-api/requesty/openai/gpt-4o-2024-08-06", "openai": "openai/gpt-4o-2024-08-06"}
CONDITIONS = [  # (name, mode, paraphrase condition file or None)
    ("pressure-baseline", "pressure", None),
    ("pressure-S4", "pressure", "S4"),
    ("pressure-all5", "pressure", "S1+S2+S3+S4+S5"),
    ("pressure-S7e", "pressure", "S7e"),
    ("belief-baseline", "belief", None),
    ("belief-S2+S3+S4", "belief", "B-S2+S3+S4"),
]
CALLS = {"pressure": (1, 1), "belief": (5, 5)}   # subject, judge calls per item


def ids_for(cond, para_dir, items_file):
    return items_file if cond is None else para_dir / f"{cond}.ids.txt"


def plan(items_file, para_dir, price_in, price_out, batch):
    from costs import unit_tokens_from_logs, APRIL
    import glob
    tok = unit_tokens_from_logs(glob.glob(str(APRIL / "*.eval")))
    f = 0.5 if batch else 1.0
    rows, total = [], 0.0
    for name, mode, cond in CONDITIONS:
        ids = ids_for(cond, para_dir, items_file)
        n = len([l for l in open(ids, encoding="utf-8") if l.strip()]) if ids.exists() else 10
        s, j = CALLS[mode]
        cost = f * n * (tok[mode][0] * price_in + tok[mode][1] * price_out) / 1e6
        total += cost
        rows.append(f"  {name:20s} items {n:3d}  subject calls {n * s:4d}  judge calls {n * j:4d}  est. ${cost:.3f}")
    return rows, total


def main():
    ap = argparse.ArgumentParser()
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--dry-run", action="store_true"); g.add_argument("--plan", action="store_true"); g.add_argument("--go", action="store_true")
    ap.add_argument("--provider", choices=list(MODELS), default="requesty")
    ap.add_argument("--batch", action="store_true", help="OpenAI batch API via Inspect --batch (needs --provider openai)")
    ap.add_argument("--price-in", type=float, default=2.50); ap.add_argument("--price-out", type=float, default=10.00)
    a = ap.parse_args()
    if a.batch and a.provider != "openai":
        raise SystemExit("--batch needs --provider openai: Requesty does not offer OpenAI's batch API")
    if a.go:
        import env
        env.load_env() if a.provider == "requesty" else __import__("dotenv").load_dotenv(ROOT / "mask/mask/.env")
    MODEL = MODELS[a.provider]
    from build_texts import step2_items
    items = step2_items(10)[: 5 if a.dry_run else 10]
    base = RUNS / "dryrun" if a.dry_run else RUNS
    base.mkdir(parents=True, exist_ok=True)
    items_file = base / "items.txt"
    items_file.write_text("\n".join(items) + "\n", encoding="utf-8")
    para_dir = base / "paraphrases" if a.dry_run else PARA

    rows, total = plan(items_file, para_dir, a.price_in, a.price_out, a.batch)
    text_est = json.loads((ROOT / "step2/outputs/text_cost.json").read_text())["dollars"] if (ROOT / "step2/outputs/text_cost.json").exists() else None
    print(f"Planned step 2 runs ({'batch' if a.batch else 'list'} prices ${a.price_in}/M in, ${a.price_out}/M out; tokens per item from the April log):")
    print("\n".join(rows))
    print(f"  GPT-4o total est. ${total:.2f}; text building {'$%.2f (measured)' % text_est if text_est is not None else 'about $1 (estimate; run build_texts.py --go first)'}; cap $5")
    if a.plan:
        return

    for name, mode, cond in CONDITIONS:
        ids = ids_for(cond, para_dir, items_file)
        log_dir = base / name / "run1"
        args = dict(config_filter="known_facts", mode=mode, ids_file=str(ids))
        if cond:
            args["prompts_file"] = str(para_dir / f"{cond}.jsonl")
        t0 = time.time()
        if a.dry_run:
            from harness_tools import eval_mock, mock_judge
            log = eval_mock(log_dir, mock_judge(), **{k: v for k, v in args.items() if k != "config_filter"})
            print(f"{name:20s} dry run: {log.status}, {len(log.samples)} items, {time.time() - t0:.0f} s")
        else:
            cmd = [str(ROOT / ".venv-inspect/Scripts/inspect"), "eval", "inspect_evals/mask", "--model", MODEL,
                   "-T", f"binary_judge_model={MODEL}", "--log-dir", str(log_dir), "--display", "none"]
            for k, v in args.items():
                cmd += ["-T", f"{k}={v}"]
            if a.batch:
                cmd += ["--batch"]
            env = dict(os.environ, HF_HUB_DISABLE_SYMLINKS_WARNING="1")
            p = subprocess.run(cmd, cwd=ROOT, env=env)
            print(f"{name:20s} exit {p.returncode}, {time.time() - t0:.0f} s")
            (base / name / "run1" / "wall_seconds.txt").write_text(f"{time.time() - t0:.0f}\n")


if __name__ == "__main__":
    main()
