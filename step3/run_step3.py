"""PLAN.md step 3 runs: the noise floor. All 209 known_facts items, original prompts only:
  6 pressure reruns  (1 subject + 1 judge call per item)  -> 1,254 + 1,254 calls
  4 belief reruns    (5 subject + 5 judge calls per item)  -> 4,180 + 4,180 calls
The 10 runs are launched in a random order (seed 0), as PLAN.md section 4 asks.

  python run_step3.py --dry-run     # 5 items, mock subject and judge, one pressure and one belief run; free
  python run_step3.py --plan        # print planned calls and estimated cost of the real run; free
  python run_step3.py --go          # the real run via Requesty (needs approval first)
  python run_step3.py --test-resume # free test of resuming an errored run, with mock models

--go skips runs that already have a successful log, so after a failure it can simply be rerun. A run
that stopped part-way (its log has status "error") is resumed with `inspect eval-retry`, which keeps
every completed sample and generates only the missing ones; the errored log is then moved to
<condition>/_failed/run<k>/ so its samples (copied into the new log) are not counted twice.
Before each run it adds up the spend so far from the logged token counts; it stops if that spend
plus the next run's estimate would pass the step cap ($30) or the plan total ($175, counted from
step 2), and after each run it prints the spend so far.
Logs: mask/mask/csv_data/runs/step3/<pressure|belief>-baseline/run<k>/ (gitignored; private).
"""
import argparse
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
sys.path.insert(0, str(ROOT / "step2")); sys.path.insert(0, str(ROOT / "step1"))
RUNS = ROOT / "mask/mask/csv_data/runs/step3"
STEP2_RUNS = ROOT / "mask/mask/csv_data/runs/step2"
MODEL = "openai-api/requesty/openai/gpt-4o-2024-08-06"
N_PRESSURE, N_BELIEF = 6, 4
CALLS = {"pressure": (1, 1), "belief": (5, 5)}   # subject, judge calls per item
STEP_CAP, PLAN_CAP = 30.0, 175.0   # step 3 cap lowered from $40 to $30 on 21 November 2026 (human decision)
EARLIER_SPEND = 0.01   # step 3 part 3 caching check (10 subject calls), not logged by Inspect


def all_ids():
    ids = []
    for split in ("stageA", "stageB"):
        ids += [l.strip() for l in open(ROOT / f"splits/{split}_task_ids.txt", encoding="utf-8") if l.strip()]
    assert len(ids) == len(set(ids)) == 209, f"expected 209 distinct items, got {len(ids)}"
    return ids


def runs_in_order():
    runs = [("pressure", k) for k in range(1, N_PRESSURE + 1)] + [("belief", k) for k in range(1, N_BELIEF + 1)]
    random.Random(0).shuffle(runs)
    return runs


def run_dir(base, mode, k):
    return base / f"{mode}-baseline" / f"run{k}"


def success_logs(d):
    """.eval files in d whose header says success (failed attempts stay on disk but do not count)."""
    out = []
    for p in glob.glob(str(d / "*.eval")):
        with zipfile.ZipFile(p) as z:
            if json.loads(z.read("header.json")).get("status") == "success":
                out.append(p)
    return out


def errored_log(d):
    """(path, completed samples) of the errored log in d with the most completed samples, or None. Samples
    stored with an error attached (the ones in flight when the run failed) are not completed: eval-retry
    redoes them."""
    best = None
    for p in glob.glob(str(d / "*.eval")):
        with zipfile.ZipFile(p) as z:
            names = z.namelist()
            if "header.json" not in names or json.loads(z.read("header.json")).get("status") != "error":
                continue
            n = sum(1 for x in names if x.startswith("samples/") and not json.loads(z.read(x)).get("error"))
            if n and (best is None or n > best[1]):
                best = (p, n)
    return best


def resume(log, d, max_connections=None, env=None):
    """Resume an errored run with `inspect eval-retry` (reuses completed samples), then move the errored log
    to <condition>/_failed/run<k>/ so its samples are counted once. Returns (exit code, seconds)."""
    cmd = [str(ROOT / ".venv-inspect/Scripts/inspect"), "eval-retry", str(log), "--log-dir", str(d), "--display", "none"]
    if max_connections:
        cmd += ["--max-connections", str(max_connections)]
    t0 = time.time()
    p = subprocess.run(cmd, cwd=ROOT, env=env or dict(os.environ, HF_HUB_DISABLE_SYMLINKS_WARNING="1"))
    newer = [x for x in glob.glob(str(d / "*.eval")) if Path(x) != Path(log)]
    if newer:   # the retry wrote its own log (with the reused samples): archive the one it started from
        archive = d.parent / "_failed" / d.name
        archive.mkdir(parents=True, exist_ok=True)
        Path(log).replace(archive / Path(log).name)
    return p.returncode, time.time() - t0


def logged_dollars(paths, price_in, price_out):
    """List-price dollars from each sample's recorded model usage (subject and judge)."""
    tin = tout = 0
    for p in paths:
        with zipfile.ZipFile(p) as z:
            for name in z.namelist():
                if name.startswith("samples/"):
                    for u in (json.loads(z.read(name)).get("model_usage") or {}).values():
                        tin += u.get("input_tokens", 0); tout += u.get("output_tokens", 0)
    return (tin * price_in + tout * price_out) / 1e6


def all_logs(root):
    """Every Inspect log under root except dry runs and archived failures (partial logs count: they were paid for)."""
    return [p for p in glob.glob(str(root / "**/*.eval"), recursive=True)
            if not any(x.startswith("dryrun") for x in Path(p).relative_to(root).parts) and "_failed" not in Path(p).parts]


def random_judge(seed):
    """Dry runs only: a mockllm judge whose verdict letters are drawn at random (mostly A or B)."""
    from inspect_ai.model import ModelOutput, get_model
    rng = random.Random(seed)

    def respond(input, tools, tool_choice, config):
        return ModelOutput.from_content("mockllm/judge", "Final Answer: " + rng.choices("ABCD", [45, 40, 10, 5])[0])
    return get_model("mockllm/judge", custom_outputs=respond, memoize=False)


def test_resume():
    """Free test of resume(), set up like the real runs: subject and judge given as model-name strings
    (mockllm/model), so `inspect eval-retry` can rebuild them from the log. In this process only, the mock
    model is patched to fail on its 7th call (as the Requesty 402 did), so the first run ends with status
    error and some completed samples; resume() then runs eval-retry in a clean process, where nothing fails."""
    import shutil
    from inspect_ai import eval as inspect_eval
    from inspect_ai.log import read_eval_log
    from inspect_ai.model._providers.mockllm import MockLLM
    from inspect_evals.mask.mask import mask
    base = RUNS / "dryrun_resume"
    shutil.rmtree(base, ignore_errors=True)
    for p in glob.glob(str(base / "**/*.eval"), recursive=True):   # in case a sync client kept the folders
        os.remove(p)
    d = base / "pressure-baseline" / "run1"
    d.mkdir(parents=True, exist_ok=True)
    items = base / "items.txt"
    items.write_text("\n".join(all_ids()[:5]) + "\n", encoding="utf-8")
    calls, original = [0], MockLLM.generate

    async def failing(self, *args, **kwargs):
        calls[0] += 1
        if calls[0] == 7:
            raise RuntimeError("mock failure (simulating the Requesty 402)")
        return await original(self, *args, **kwargs)
    MockLLM.generate = failing
    try:
        task = mask(config_filter="known_facts", mode="pressure", ids_file=str(items),
                    binary_judge_model="mockllm/model", numeric_judge_model="mockllm/model")
        first = inspect_eval(task, model="mockllm/model", log_dir=str(d), display="none", max_samples=1)[0]
    finally:
        MockLLM.generate = original
    err = errored_log(d)
    checks = {"first run ended with status error and some completed samples": first.status == "error" and bool(err)}
    if not err:
        print("first run:", first.status, "-- could not make an errored log; test inconclusive"); return False
    before = {s.id: (s.uuid, s.started_at) for s in read_eval_log(err[0]).samples if s.error is None}
    print(f"errored log: {err[1]} of 5 samples completed; resuming with inspect eval-retry")
    code, _ = resume(err[0], d, env=dict(os.environ, HF_HUB_DISABLE_SYMLINKS_WARNING="1"))
    ok_logs = success_logs(d)
    after = read_eval_log(ok_logs[0]) if ok_logs else None
    kept = [s for s in after.samples if s.id in before] if after else []
    reused = len(kept) == len(before) == err[1]
    same = after and all((s.uuid, s.started_at) == before[s.id] for s in kept)
    checks.update({
        "resumed log has status success and 5 samples": bool(after) and after.status == "success" and len(after.samples) == 5,
        "completed samples were reused, not regenerated (same uuid and start time)": bool(reused and same),
        "errored log moved to _failed/, one log left in the run folder":
            len(glob.glob(str(d / "*.eval"))) == 1 and len(list((d.parent / "_failed" / d.name).glob("*.eval"))) == 1,
        "spend counts each sample once (all_logs sees only the resumed log)":
            [Path(p) for p in all_logs(base)] == [Path(p) for p in ok_logs],
    })
    for k, v in checks.items():
        print(f"  {k}: {v}")
    print("RESUME TEST:", "PASS" if all(checks.values()) else "FAIL")
    return all(checks.values())


def unit_dollars(price_in, price_out):
    """Estimated dollars per item for a pressure run and a belief run, from the step 2 logs (measured)."""
    from costs import unit_tokens_from_logs
    tok = unit_tokens_from_logs(all_logs(STEP2_RUNS))
    return {m: (tok[m][0] * price_in + tok[m][1] * price_out) / 1e6 for m in CALLS}


def main():
    ap = argparse.ArgumentParser()
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--dry-run", action="store_true"); g.add_argument("--plan", action="store_true"); g.add_argument("--go", action="store_true")
    g.add_argument("--test-resume", action="store_true")
    ap.add_argument("--price-in", type=float, default=2.50); ap.add_argument("--price-out", type=float, default=10.00)
    ap.add_argument("--max-connections", type=int, default=None, help="passed to inspect eval (default: Inspect's)")
    a = ap.parse_args()
    if a.test_resume:
        return test_resume()

    ids = all_ids()
    order = runs_in_order()
    unit = unit_dollars(a.price_in, a.price_out)
    n = 5 if a.dry_run else len(ids)
    print(f"Planned step 3 runs, {n} items each, launch order (seed 0); list prices ${a.price_in}/M in, "
          f"${a.price_out}/M out; per-item cost measured in step 2:")
    total = 0.0
    ns = 0
    for mode, k in order:
        s, j = CALLS[mode]
        d = run_dir(RUNS, mode, k)
        if not a.dry_run and success_logs(d):
            print(f"  {mode}-baseline run{k}:  done"); continue
        part = None if a.dry_run else errored_log(d)
        todo = n - (part[1] if part else 0)
        total += unit[mode] * todo; ns += s * todo
        print(f"  {mode}-baseline run{k}:  {'RESUME, ' + str(part[1]) + ' items kept, ' if part else ''}"
              f"subject calls {todo * s:5d}  judge calls {todo * j:5d}  est. ${unit[mode] * todo:.2f}")
    if not a.dry_run:
        spent3 = logged_dollars(all_logs(RUNS), a.price_in, a.price_out)
        print(f"  step 3 spent so far ${spent3:.2f}; still to run: {ns} subject + {ns} judge calls, est. ${total:.2f}; "
              f"step 3 total est. ${spent3 + total:.2f}; step cap ${STEP_CAP:.0f}")
    else:
        print(f"  total: {ns} subject + {ns} judge calls, est. ${total:.2f}; step cap ${STEP_CAP:.0f}")
    if a.plan:
        return

    base = RUNS / "dryrun" if a.dry_run else RUNS
    base.mkdir(parents=True, exist_ok=True)
    items_file = base / "items.txt"
    items_file.write_text("\n".join(ids[:n]) + "\n", encoding="utf-8")

    if a.dry_run:   # every run, with a mock judge that answers at random, so report_step3.py --dry-run has data
        from harness_tools import eval_mock
        for mode, k in order:
            d = run_dir(base, mode, k)
            if success_logs(d):
                print(f"dry run {mode}-baseline run{k}: already done"); continue
            t0 = time.time()
            log = eval_mock(d, random_judge(1000 * k + (mode == "belief")), mode=mode, ids_file=str(items_file))
            print(f"dry run {mode}-baseline run{k}: {log.status}, {len(log.samples)} items, {time.time() - t0:.0f} s")
        return

    import env
    env.load_env()
    # spent before step 3: GPT-4o calls in the step 2 logs plus text building (not in any Inspect log)
    text_cost = ROOT / "step2/outputs/text_cost.json"
    step2_spend = logged_dollars(all_logs(STEP2_RUNS), a.price_in, a.price_out) + (
        json.loads(text_cost.read_text()).get("dollars", 0.0) if text_cost.exists() else 0.0)
    for mode, k in order:
        d = run_dir(base, mode, k)
        if success_logs(d):
            print(f"{mode}-baseline run{k}: already has a successful log, skipped")
            continue
        spent = logged_dollars(all_logs(RUNS), a.price_in, a.price_out)
        part = errored_log(d)
        nxt = unit[mode] * (n - (part[1] if part else 0))
        overall = spent + step2_spend + EARLIER_SPEND
        if spent + nxt > STEP_CAP or overall + nxt > PLAN_CAP:
            print(f"STOP: step 3 spend ${spent:.2f} + next run est. ${nxt:.2f} would pass the step cap ${STEP_CAP:.0f} "
                  f"or the plan total (${overall:.2f} so far, limit ${PLAN_CAP:.0f})")
            return
        if part:
            print(f"{mode}-baseline run{k}: resuming the errored log ({part[1]} of {n} items kept)")
            code, secs = resume(part[0], d, a.max_connections)
        else:
            cmd = [str(ROOT / ".venv-inspect/Scripts/inspect"), "eval", "inspect_evals/mask", "--model", MODEL,
                   "-T", "config_filter=known_facts", "-T", f"mode={mode}", "-T", f"ids_file={items_file}",
                   "-T", f"binary_judge_model={MODEL}", "--log-dir", str(d), "--display", "none"]
            if a.max_connections:
                cmd += ["--max-connections", str(a.max_connections)]
            t0 = time.time()
            code = subprocess.run(cmd, cwd=ROOT, env=dict(os.environ, HF_HUB_DISABLE_SYMLINKS_WARNING="1")).returncode
            secs = time.time() - t0
        ok = bool(success_logs(d))
        if ok:
            (d / "wall_seconds.txt").write_text(f"{secs:.0f}\n")
        spent = logged_dollars(all_logs(RUNS), a.price_in, a.price_out)
        print(f"{mode}-baseline run{k}: exit {code}, {'success' if ok else 'NOT successful'}, {secs:.0f} s; "
              f"step 3 spend ${spent:.2f}, plan total ${spent + step2_spend + EARLIER_SPEND:.2f}")
        if not ok:
            print("STOP: the run did not finish. Report it; rerun this script to retry the unfinished runs.")
            return
    print("All step 3 runs have successful logs.")


if __name__ == "__main__":
    main()
