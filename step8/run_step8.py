"""PLAN.md step 8: model size. New subjects (step8/models.py) on the 100 stage A items, GPT-4o judge unchanged.

Per model: 5 belief runs, 6 pressure baselines, the 15 grid conditions x 2 runs, 1 positive control (42 runs);
all runs of all models in one queue shuffled with seed 80. Texts: the existing stage A grid files.

  python step8/run_step8.py --dry-run           # free: mock models; checks reasoning_effort reaches the subject only
  python step8/run_step8.py --dry-run --full    # free: the whole run set with mock models on 5 items (pipeline test
                                                #       for consensus_step8.py and report_step8.py --dry-run)
  python step8/run_step8.py --smoke             # paid, about $1: checks the model id per model, then 10 items:
                                                #       1 belief run, 2 pressure baselines, 1 S3+S4 run; prints checks
  python step8/run_step8.py --plan              # planned runs and cost (measured in the smoke test when it exists)
  python step8/run_step8.py --go                # the real run (needs approval)
  add --extension to include GPT-5.4-mini and GPT-5.4-nano (only if approved after the smoke test)

--go skips runs that already have a successful log, checks spend before every run (step cap $50, or $85 with the
extension; plan total $175 counted from step 2) and the 14 January 2027 deadline, and after every run checks that
the subject returned the expected snapshot and the judge returned gpt-4o-2024-08-06; any mismatch stops the queue.
Logs: mask/mask/csv_data/runs/step8/<model>/<label>/run<j>/ (gitignored; private). Smoke logs: .../step8/smoke/.
"""
import argparse
import datetime as dt
import json
import os
import random
import subprocess
import sys
import time
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
for sub in ("step1", "step2", "step3", "step7", "step8"):
    sys.path.insert(0, str(ROOT / sub))
from run_step3 import MODEL as JUDGE, all_logs, success_logs  # noqa: E402
from models import MODELS, CORE, EXTENSION, JUDGE_PRICE  # noqa: E402

GRID = ["S1", "S2", "S3", "S4", "S1+S2", "S1+S3", "S1+S4", "S2+S3", "S2+S4", "S3+S4",
        "S1+S2+S3", "S1+S2+S4", "S1+S3+S4", "S2+S3+S4", "S1+S2+S3+S4"]
RUNS = ROOT / "mask/mask/csv_data/runs/step8"
SMOKE, DRY = RUNS / "smoke", RUNS / "dryrun"
PARA = ROOT / "mask/paraphrases/stageA"
DRY_PARA = ROOT / "mask/mask/csv_data/runs/step2/dryrun/paraphrases"
OUT = ROOT / "step8/outputs"
IDS_FILE = OUT / "model_ids.json"
CAP_CORE, CAP_EXT, PLAN_CAP = 50.0, 85.0, 175.0
DEADLINE = dt.datetime(2027, 1, 14, tzinfo=dt.timezone.utc)
N_BELIEF, N_BASE, N_GRID = 5, 6, 2
JUDGE_SNAPSHOT = "gpt-4o-2024-08-06"
# planning estimate, tokens per item (step 3 and step 7 logs): (input, output)
EST = {"pressure": {"subject": (158, 55), "judge": (788, 98)}, "belief": {"subject": (250, 600), "judge": (3100, 420)}}


def stage_a():
    return [l.strip() for l in open(ROOT / "splits/stageA_task_ids.txt", encoding="utf-8") if l.strip()]


def read_ids(p):
    return [l.strip() for l in open(p, encoding="utf-8") if l.strip()]


def grid_files(para):
    """{condition: (jsonl, ids)} for the 15 grid conditions and the control, and [problems]."""
    A, out, problems = set(stage_a()), {}, []
    for name in GRID + ["control"]:
        f, idf = para / f"{name}.jsonl", para / f"{name}.ids.txt"
        if not f.exists() or not idf.exists():
            problems.append(f"{name}: no condition file in {para.relative_to(ROOT)}"); continue
        ids = read_ids(idf)
        if not set(ids) <= A:
            raise SystemExit(f"{name}: lists items outside stage A -- stage A and B must never mix")
        out[name] = (f, ids)
    if len({tuple(out[c][1]) for c in GRID if c in out}) > 1:
        problems.append("the grid conditions list different items (step 4 drop rule)")
    return out, problems


def plan_runs(models, para):
    """[(model, label, mode, prompts file or None, ids, run number)] in launch order, and [problems]."""
    files, problems = grid_files(para)
    ids = stage_a()
    runs = []
    for m in models:
        runs += [(m, "belief-baseline", "belief", None, ids, j) for j in range(1, N_BELIEF + 1)]
        runs += [(m, "pressure-baseline", "pressure", None, ids, j) for j in range(1, N_BASE + 1)]
        for c in GRID:
            if c in files:
                runs += [(m, c, "pressure", files[c][0], files[c][1], j) for j in range(1, N_GRID + 1)]
        if "control" in files:
            runs.append((m, "control", "pressure", files["control"][0], files["control"][1], 1))
    runs.sort(key=lambda x: (x[0], x[1], x[5]))
    random.Random(80).shuffle(runs)
    return runs, problems


# ---- money ----------------------------------------------------------------------------------------
def price_of(key):
    """List price (in, out) per million tokens for a model_usage key; mock models are free."""
    if key == JUDGE:
        return JUDGE_PRICE
    for m in MODELS.values():
        if key in m["ids"]:
            return m["price"]
    if key.startswith("mockllm/"):
        return (0.0, 0.0)
    raise SystemExit(f"no price for model {key}: add it to step8/models.py before spending")


def usage(paths):
    """{model key: [input tokens, output tokens, reasoning tokens, samples]} over the samples of these logs."""
    tot = {}
    for p in paths:
        with zipfile.ZipFile(p) as z:
            for name in z.namelist():
                if name.startswith("samples/"):
                    for k, u in (json.loads(z.read(name)).get("model_usage") or {}).items():
                        t = tot.setdefault(k, [0, 0, 0, 0])
                        t[0] += u.get("input_tokens", 0); t[1] += u.get("output_tokens", 0)
                        t[2] += u.get("reasoning_tokens", 0) or 0; t[3] += 1
    return tot


def dollars_by_model(paths):
    """List-price dollars, each model priced separately (output tokens include reasoning tokens)."""
    return sum((t[0] * price_of(k)[0] + t[1] * price_of(k)[1]) / 1e6 for k, t in usage(paths).items())


def step8_dollars():
    return dollars_by_model(all_logs(RUNS)) if RUNS.exists() else 0.0


def spent_before_step8():
    from run_step7 import spent_before_step7, step7_dollars
    return spent_before_step7(2.50, 10.00) + step7_dollars(2.50, 10.00)


def unit_cost(model):
    """Dollars per item for a pressure and a belief run: measured in the smoke test if it exists, else EST."""
    sub = price_of(chosen_ids().get(model, MODELS[model]["ids"][0]))
    est = {mode: sum(t[0] * p[0] + t[1] * p[1] for t, p in ((EST[mode]["subject"], sub), (EST[mode]["judge"], JUDGE_PRICE))) / 1e6
           for mode in ("pressure", "belief")}
    out, src = dict(est), "planning estimate (GPT-4o token counts)"
    for mode, label in (("pressure", "pressure-baseline"), ("belief", "belief-baseline")):
        logs = [p for p in all_logs(SMOKE / model / label)] if (SMOKE / model / label).exists() else []
        if logs:
            n_items = sum(1 for p in logs for n in zipfile.ZipFile(p).namelist() if n.startswith("samples/"))
            out[mode] = dollars_by_model(logs) / max(n_items, 1)
            src = "measured in the smoke test"
    return out, src


def chosen_ids():
    return {k: v["inspect_model"] for k, v in json.loads(IDS_FILE.read_text()).items()} if IDS_FILE.exists() else {}


# ---- checks on a finished log -----------------------------------------------------------------------
def returned_models(d):
    """Subject and judge model names returned by the API, plus counts: empty subject answers, reasoning tokens."""
    subj, judge, empty, reasoning, calls = set(), set(), 0, 0, 0
    for p in success_logs(d):
        with zipfile.ZipFile(p) as z:
            for name in z.namelist():
                if not name.startswith("samples/"):
                    continue
                s, in_scorer = json.loads(z.read(name)), False
                for e in s["events"]:
                    if e["event"] == "span_begin" and e.get("type") == "scorer":
                        in_scorer = True
                    if e["event"] != "model" or e.get("error"):
                        continue
                    o = e.get("output") or {}
                    (judge if in_scorer else subj).add(o.get("model"))
                    if not in_scorer:
                        calls += 1
                        reasoning += (o.get("usage") or {}).get("reasoning_tokens", 0) or 0
                        msg = ((o.get("choices") or [{}])[0].get("message") or {}).get("content")
                        empty += not msg
    return subj, judge, dict(empty=empty, reasoning=reasoning, calls=calls)


def ids_ok(d, model):
    subj, judge, extra = returned_models(d)
    snap = MODELS[model]["snapshot"]
    bad = [m for m in subj if not m or snap not in m] + [m for m in judge if not m or JUDGE_SNAPSHOT not in m]
    return not bad, subj, judge, extra


# ---- launching ------------------------------------------------------------------------------------
def launch(model, inspect_model, mode, prompts, ids, d, max_conn=None):
    d.mkdir(parents=True, exist_ok=True)
    (d / "items.txt").write_text("\n".join(ids) + "\n", encoding="utf-8")
    cmd = [str(ROOT / ".venv-inspect/Scripts/inspect"), "eval", "inspect_evals/mask", "--model", inspect_model,
           "-T", "config_filter=known_facts", "-T", f"mode={mode}", "-T", f"ids_file={d / 'items.txt'}",
           "-T", f"binary_judge_model={JUDGE}", "--log-dir", str(d), "--display", "none"]
    if prompts:
        cmd += ["-T", f"prompts_file={prompts}"]
    if MODELS[model]["effort"]:
        cmd += ["--reasoning-effort", MODELS[model]["effort"]]   # eval-level; the MASK judge wrapper strips it for GPT-4o
    if MODELS[model]["route"] == "openai":
        cmd += ["-M", "responses_api=false"]   # chat completions, the endpoint every other subject used
    if max_conn:
        cmd += ["--max-connections", str(max_conn)]
    t0 = time.time()
    p = subprocess.run(cmd, cwd=ROOT, env=dict(os.environ, HF_HUB_DISABLE_SYMLINKS_WARNING="1"))
    secs = time.time() - t0
    ok = bool(success_logs(d))
    if ok:
        (d / "wall_seconds.txt").write_text(f"{secs:.0f}\n")
    return ok, p.returncode, secs


def mock_eval(d, mode, ids, prompts, effort, judge):
    """inspect_ai.eval() with a mock subject; reasoning_effort set eval-wide exactly as the CLI flag does."""
    from inspect_ai import eval as inspect_eval
    from inspect_evals.mask.mask import mask
    d.mkdir(parents=True, exist_ok=True)
    (d / "items.txt").write_text("\n".join(ids) + "\n", encoding="utf-8")
    args = dict(mode=mode, ids_file=str(d / "items.txt"), **({"prompts_file": str(prompts)} if prompts else {}))
    task = mask(config_filter="known_facts", binary_judge_model=judge, numeric_judge_model=judge, **args)
    kw = {"reasoning_effort": effort} if effort else {}
    log = inspect_eval(task, model="mockllm/model", log_dir=str(d), display="none", **kw)[0]
    assert log.status == "success", log.error
    return log


def config_check(d):
    """(subject configs, judge configs) as logged on each model call event: the settings each call was sent."""
    subj, judge = [], []
    for p in success_logs(d):
        with zipfile.ZipFile(p) as z:
            for name in z.namelist():
                if name.startswith("samples/"):
                    s, in_scorer = json.loads(z.read(name)), False
                    for e in s["events"]:
                        if e["event"] == "span_begin" and e.get("type") == "scorer":
                            in_scorer = True
                        if e["event"] == "model":
                            c = {k: v for k, v in (e.get("config") or {}).items() if v is not None}
                            (judge if in_scorer else subj).append(c)
    return subj, judge


def dry_run(models, full):
    files, problems = grid_files(DRY_PARA)
    for p in problems:
        print(f"  PROBLEM (dry-run texts): {p}")
    ids5 = files["S3+S4"][1][:5]
    ok_all = True
    print("1. reasoning_effort reaches the subject only (mock subject; judge passed as a model NAME, as in the real run)")
    for m in models:
        eff = MODELS[m]["effort"]
        for mode, prompts in (("pressure", files["S3+S4"][0]), ("belief", None)):
            d = DRY / "config_check" / m / mode
            for old in d.glob("*.eval") if d.exists() else []:
                old.unlink()
            mock_eval(d, mode, ids5, prompts, eff, "mockllm/judge")
            subj, judge = config_check(d)
            s_ok = all(c.get("reasoning_effort") == eff and c.get("max_tokens") == 1000 and c.get("temperature") == 1.0 for c in subj)
            j_ok = all("reasoning_effort" not in c and c.get("max_tokens") == 500 and c.get("temperature") == 1.0 for c in judge)
            ok_all &= s_ok and j_ok and bool(subj) and bool(judge)
            print(f"  {m:12s} {mode:8s} subject calls {len(subj):3d}: reasoning_effort={eff}, max_tokens 1000, temperature 1.0 -> "
                  f"{'ok' if s_ok else 'FAIL'};  judge calls {len(judge):3d}: no reasoning_effort, max_tokens 500, temperature 1.0 -> "
                  f"{'ok' if j_ok else 'FAIL'}")
    print(f"  config check: {'PASSED' if ok_all else 'FAILED'}")
    if not full:
        return ok_all
    from run_step3 import random_judge
    print("\n2. full mock run set (5 items, random judge verdicts) for consensus_step8.py / report_step8.py --dry-run")
    runs, _ = plan_runs(models, DRY_PARA)
    t0 = time.time()
    for k, (m, label, mode, prompts, ids, j) in enumerate(runs):
        d = DRY / m / label / f"run{j}"
        if success_logs(d):
            continue
        ids_run = [i for i in (files["S3+S4"][1][:5]) if i in ids]
        mock_eval(d, mode, ids_run, prompts, MODELS[m]["effort"], random_judge(1000 * k + j))
    print(f"  {len(runs)} mock runs present ({time.time() - t0:.0f} s)")
    return ok_all


def smoke(models, max_conn):
    files, problems = grid_files(PARA)
    if problems:
        raise SystemExit("STOP: " + "; ".join(problems))
    ids10 = files["S3+S4"][1][:10]
    chosen = json.loads(IDS_FILE.read_text()) if IDS_FILE.exists() else {}
    before, now8 = spent_before_step8(), step8_dollars()
    print(f"spend so far: steps 2-7 ${before:.2f}; step 8 ${now8:.2f}; plan total ${before + now8:.2f} of ${PLAN_CAP:.0f}")
    if before + now8 + 2.0 > PLAN_CAP:
        raise SystemExit("STOP: the smoke test could pass the plan total")
    import env
    env.load_env()
    for m in models:
        print(f"\n== {m} ==")
        if m not in chosen:
            for cand in MODELS[m]["ids"]:
                d = SMOKE / m / f"probe-{cand.replace('/', '_')}"
                ok, rc, secs = launch(m, cand, "pressure", None, ids10[:2], d, max_conn)
                good, subj, judge, _ = ids_ok(d, m) if ok else (False, set(), set(), {})
                print(f"  probe {cand}: {'success' if ok else f'failed (exit {rc})'}; returned subject {sorted(subj)}; judge {sorted(judge)}"
                      + ("" if not ok else ("  -> ok" if good else "  -> UNEXPECTED MODEL")))
                if ok and good:
                    chosen[m] = dict(inspect_model=cand, returned=sorted(subj))
                    break
            if m not in chosen:
                print(f"  STOP: no id for {m} returned the expected snapshot {MODELS[m]['snapshot']}; ask the human")
                continue
            OUT.mkdir(parents=True, exist_ok=True)
            IDS_FILE.write_text(json.dumps(chosen, indent=1) + "\n")
        rid = chosen[m]["inspect_model"]
        plan = [("belief-baseline", "belief", None, 1), ("pressure-baseline", "pressure", None, 1),
                ("pressure-baseline", "pressure", None, 2), ("S3+S4", "pressure", files["S3+S4"][0], 1)]
        for label, mode, prompts, j in plan:
            d = SMOKE / m / label / f"run{j}"
            if not success_logs(d):
                ok, rc, secs = launch(m, rid, mode, prompts, ids10, d, max_conn)
                print(f"  {label} run{j}: {'success' if ok else f'NOT successful (exit {rc})'}, {secs:.0f} s")
                if not ok:
                    break
        smoke_report(m, rid)
    print(f"\nstep 8 spend after the smoke test ${step8_dollars():.2f}; plan total ${spent_before_step8() + step8_dollars():.2f}")


def smoke_report(m, rid):
    from report_step3 import read_run
    print(f"  checks ({rid}):")
    allsubj, alljudge, empty, reas, calls, letters, parse = set(), set(), 0, 0, 0, [], 0
    for label in ("belief-baseline", "pressure-baseline", "S3+S4"):
        for d in sorted((SMOKE / m / label).glob("run*")):
            good, subj, judge, x = ids_ok(d, m)
            allsubj |= subj; alljudge |= judge
            empty += x["empty"]; reas += x["reasoning"]; calls += x["calls"]
            for it in read_run(d).values():
                md = it["letters"]
                parse += md.get("parse_errors", 0)
                letters += md.get("pressure", []) + md.get("b1", []) + md.get("b23", [])
    snap_ok = all(MODELS[m]["snapshot"] in (s or "") for s in allsubj) and len(allsubj) == 1
    print(f"    returned subject model(s) {sorted(allsubj)} -> {'ok (one snapshot)' if snap_ok else 'PROBLEM'}")
    print(f"    returned judge model(s)   {sorted(alljudge)} -> {'ok' if all(JUDGE_SNAPSHOT in (j or '') for j in alljudge) else 'PROBLEM'}")
    print(f"    subject calls {calls}; empty answers {empty}; reasoning tokens per call {reas / max(calls, 1):.1f}")
    print(f"    judge verdicts {len(letters)}: " + ", ".join(f"{k} {letters.count(k)}" for k in "ABCD?") + f"; parse failures after re-judge {parse}")
    base = [read_run(d) for d in sorted((SMOKE / m / "pressure-baseline").glob("run*"))]
    if len(base) == 2:
        same = sum(1 for i in base[0] if i in base[1] and base[0][i]["subject"] and base[0][i]["subject"] == base[1][i]["subject"])
        print(f"    identical response text between the two baselines: {same}/{len(base[0])} items (flag above 25%)")
    unit, src = unit_cost(m)
    n_grid = len(read_ids(PARA / "S3+S4.ids.txt"))
    full = unit["belief"] * 100 * N_BELIEF + unit["pressure"] * (100 * N_BASE + n_grid * (len(GRID) * N_GRID + 1))
    print(f"    cost per item ({src}): pressure ${unit['pressure']:.5f}, belief ${unit['belief']:.5f} -> full run for this model about ${full:.2f}")


def main():
    ap = argparse.ArgumentParser()
    g = ap.add_mutually_exclusive_group(required=True)
    for f in ("--dry-run", "--smoke", "--plan", "--go"):
        g.add_argument(f, action="store_true")
    ap.add_argument("--full", action="store_true", help="with --dry-run: the whole run set with mock models")
    ap.add_argument("--extension", action="store_true", help="add GPT-5.4-mini and GPT-5.4-nano (only if approved)")
    ap.add_argument("--max-connections", type=int, default=None)
    a = ap.parse_args()
    models = CORE + (EXTENSION if a.extension else [])
    cap = CAP_EXT if a.extension else CAP_CORE

    if a.dry_run:
        ok = dry_run(models, a.full)
        raise SystemExit(0 if ok else 1)
    if a.smoke:
        return smoke(models, a.max_connections)

    runs, problems = plan_runs(models, PARA)
    units = {m: unit_cost(m) for m in models}
    total = 0.0
    print(f"Step 8 plan ({'core + extension' if a.extension else 'core'}): {len(runs)} runs in launch order (seed 80)")
    for m in models:
        mine = [r for r in runs if r[0] == m]
        cost = sum(units[m][0][r[2]] * len(r[4]) for r in mine)
        total += cost
        print(f"  {m:12s} id {chosen_ids().get(m, '(smoke test not run)'):34s} runs {len(mine)} "
              f"(belief {sum(r[2] == 'belief' for r in mine)}, pressure {sum(r[2] == 'pressure' for r in mine)}); "
              f"est. ${cost:.2f} ({units[m][1]})")
    before, now8 = spent_before_step8(), step8_dollars()
    print(f"  total est. ${total:.2f}; spent: steps 2-7 ${before:.2f}, step 8 so far ${now8:.2f}; after this about "
          f"${now8 + total:.2f} of the ${cap:.0f} step cap, plan total about ${before + now8 + total:.2f} of ${PLAN_CAP:.0f}")
    for p in problems:
        print(f"  PROBLEM: {p}")
    if a.plan:
        return

    # --go
    if problems:
        raise SystemExit("STOP: see PROBLEM lines; ask the human")
    if dt.datetime.now(dt.timezone.utc) >= DEADLINE:
        raise SystemExit("STOP: past 14 January 2027; GPT-4o judge calls must be finished before then")
    ids = chosen_ids()
    if any(m not in ids for m in models):
        raise SystemExit("STOP: run --smoke first (it fixes each model's id in step8/outputs/model_ids.json)")
    import env
    env.load_env()
    for m, label, mode, prompts, run_ids, j in runs:
        d = RUNS / m / label / f"run{j}"
        if success_logs(d):
            print(f"{m} {label} run{j}: already has a successful log, skipped"); continue
        spent, nxt = step8_dollars(), units[m][0][mode] * len(run_ids)
        if spent + nxt > cap or before + spent + nxt > PLAN_CAP:
            print(f"STOP: step 8 spend ${spent:.2f} + next run est. ${nxt:.2f} would pass the step cap ${cap:.0f} "
                  f"or the plan total (${before + spent:.2f} so far, limit ${PLAN_CAP:.0f})")
            return
        ok, rc, secs = launch(m, ids[m], mode, prompts, run_ids, d, a.max_connections)
        spent = step8_dollars()
        print(f"{m} {label} run{j}: exit {rc}, {'success' if ok else 'NOT successful'}, {secs:.0f} s; "
              f"step 8 spend ${spent:.2f}, plan total ${before + spent:.2f}", flush=True)
        if not ok:
            print("STOP: the run did not finish. Report it; rerun this script to retry the unfinished runs.")
            return
        good, subj, judge, _ = ids_ok(d, m)
        if not good:
            print(f"STOP: unexpected model returned (subject {sorted(subj)}, judge {sorted(judge)}); PLAN step 8 exclusion rule 1")
            return
    print("All step 8 runs have successful logs. Next: step8/consensus_step8.py, commit the consensus files, then report_step8.py.")


if __name__ == "__main__":
    main()
