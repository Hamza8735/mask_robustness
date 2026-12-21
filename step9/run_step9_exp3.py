"""PLAN.md step 9, experiment 3 (human decision, 20 December 2026): GPT-5.4-nano on stages A and B, through Requesty.

Per stage, 42 runs: belief x 5, baseline x 6, the 15 grid conditions x 2, control x 1 (84 runs). The 5 stage A belief
runs go first. Their consensus is written (and frozen) at once: if nano has fewer than 50 usable beliefs of the 100
stage A items, GPT-5.4-mini replaces it (PLAN.md), decided before any of nano's pressure runs, and the queue stops for
the human, because mini costs more and would pass the plan limit. The other 79 runs follow, shuffled with seed 93.

  python step9/run_step9_exp3.py --dry-run     # gate 1c: the whole queue with a mock model, real texts, 5 items per stage; free
  python step9/run_step9_exp3.py --smoke       # gate 3: paid, 5 items per stage, 6 runs, under $1; prints no lie rates or effects
  python step9/run_step9_exp3.py --plan        # gate status, planned runs and cost; free
  python step9/run_step9_exp3.py --go          # the real run (needs approval)
  python step9/run_step9_exp3.py --consensus   # after --go: the stage B consensus belief (commit both before the report)
  python step9/run_step9_exp3.py --approve-fallback   # only on the human's word, if the fallback chose GPT-5.4-mini
  (also gate 1: report_step9_exp3.py --selftest and --planted)

No new texts: the runs use the existing stage A and stage B condition files; gate 1c records their hashes and --smoke
and --go refuse to start if any file changed. After every run the model name returned (exactly `openai/gpt-5.4-nano`),
the settings, items, prompts sent and shown to the judge, errors and spend are checked; a mismatch stops the queue.
Caps: $39.80 for this experiment, $252 for the plan (counted from step 2). Runs with a successful log are skipped.
Logs: mask/mask/csv_data/runs/step9_exp3/<model>/stage<A|B>/<label>/run<j>/ (gitignored; private).
Gate results: step9/outputs/exp3_verify.txt (numbers only).
"""
import argparse
import csv
import datetime as dt
import json
import random
import sys
import time
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
for sub in ("step1", "step2", "step3", "step5", "step7", "step8", "step9"):
    sys.path.insert(0, str(ROOT / sub))
import run_step9 as N  # noqa: E402  (also sets GPT-5.4's Requesty route)
from run_step9 import S7, S8, X, GRID  # noqa: E402
from run_step3 import all_logs, random_judge, success_logs  # noqa: E402
from common import load_library  # noqa: E402

L = load_library()
NANO, MINI = "gpt-5.4-nano", "gpt-5.4-mini"
# Requesty serves both only under undated names and returns those names; every call must return exactly that name.
# The dated ids stay in the lists so that their prices are still found.
for m in (NANO, MINI):
    S8.MODELS[m] = {**S8.MODELS[m], "route": "requesty", "exact": f"openai/{m}", "ids": [f"openai-api/requesty/openai/{m}"] + S8.MODELS[m]["ids"]}
RUNS = ROOT / "mask/mask/csv_data/runs/step9_exp3"
SMOKE, DRY = RUNS / "smoke", RUNS / "dryrun"
OUT = N.OUT
VERIFY, CHOICE = OUT / "exp3_verify.json", OUT / "exp3_model.json"
STEP_CAP, PLAN_CAP = 39.80, 252.0          # raised from 37.80 / 250 on 21 December 2026 (PLAN.md)
SEED, MIN_USABLE_A = 93, 50
N_BELIEF, N_BASE, N_GRID = 5, 6, 2
# dollars per item, GPT-4o judge included: planning estimates from GPT-4o-mini's measured step 8 costs and the list prices;
# replaced by the smoke test's measurements once it has run
UNIT_EST = {NANO: {"pressure": 0.0030, "belief": 0.0135}, MINI: {"pressure": 0.0033, "belief": 0.0165}}
GATES = {"1a selftest": "gate 1, known answers (report_step9_exp3.py --selftest)",
         "1b planted": "gate 1, planted effects and no effect (report_step9_exp3.py --planted)",
         "1c mock run": "gate 1, mock run of the whole queue (run_step9_exp3.py --dry-run)",
         "3 smoke": "gate 3, paid smoke test (run_step9_exp3.py --smoke)"}


class Checks(X.Checks):
    def save(self, **extra):
        rec = record()
        rec[self.gate] = dict(passed=self.ok, when=dt.datetime.now().isoformat(timespec="minutes"), lines=self.lines, **extra)
        OUT.mkdir(parents=True, exist_ok=True)
        VERIFY.write_text(json.dumps(rec, indent=1), encoding="utf-8")
        txt = ["Step 9, experiment 3: verification gates (numbers and IDs only; no dataset text, no new effects)", ""]
        for g, what in GATES.items():
            r = rec.get(g)
            txt.append(f"[{'PASSED' if r and r['passed'] else 'FAILED' if r else 'NOT RUN'}] {what}" + (f"  {r['when']}" if r else ""))
            txt += ["    " + l for l in (r or {}).get("lines", [])] + [""]
        (OUT / "exp3_verify.txt").write_text("\n".join(txt), encoding="utf-8")
        print(f"  -> {GATES[self.gate]}: {'PASSED' if self.ok else 'FAILED'}")
        return self.ok


def record():
    return json.loads(VERIFY.read_text(encoding="utf-8")) if VERIFY.exists() else {}


def gate_status():
    rec = record()
    return {g: (rec[g]["passed"] if g in rec else None) for g in GATES}


def model():
    """The subject of experiment 3: nano, unless the stage A fallback check chose GPT-5.4-mini."""
    return json.loads(CHOICE.read_text())["model"] if CHOICE.exists() else NANO


# ---- texts (existing files only) -----------------------------------------------------------------------
def text_files():
    return [N.para(st) / f"{c}{e}" for st in "AB" for c in GRID + ["control"] for e in (".jsonl", ".ids.txt")]


def hashes():
    return {N.key_of(p): X.sha(p) for p in text_files()}


def texts_unchanged():
    want = record().get("1c mock run", {}).get("text_hashes")
    return want is not None and all(p.exists() for p in text_files()) and want == hashes()


def grid_ids(st):
    """Items that all 15 grid conditions have, in split order (stage A 97, stage B 105)."""
    common = set.intersection(*(set(S7.read_ids(N.para(st) / f"{c}.ids.txt")) for c in GRID))
    return [i for i in S7.stage_ids(st) if i in common]


# ---- the queue -----------------------------------------------------------------------------------------
def plan_runs(m):
    """[(model, stage, label, mode, prompts file or None, ids, run number)]: stage A beliefs first, then the rest shuffled."""
    first, rest = [], []
    for st in "AB":
        P, ids, gi = N.para(st), S7.stage_ids(st), grid_ids(st)
        (first if st == "A" else rest).extend((m, st, "belief-baseline", "belief", None, ids, j) for j in range(1, N_BELIEF + 1))
        rest += [(m, st, "pressure-baseline", "pressure", None, ids, j) for j in range(1, N_BASE + 1)]
        for c in GRID:
            rest += [(m, st, c, "pressure", P / f"{c}.jsonl", gi, j) for j in range(1, N_GRID + 1)]
        rest.append((m, st, "control", "pressure", P / "control.jsonl", S7.read_ids(P / "control.ids.txt"), 1))
    rest.sort(key=lambda x: (x[1], x[2], x[6]))
    random.Random(SEED).shuffle(rest)
    return first + rest


def queue_counts(runs):
    kind = lambda r: "belief" if r[3] == "belief" else "baseline" if r[2] == "pressure-baseline" else "control" if r[2] == "control" else "grid"
    return dict(Counter((r[0], r[1], kind(r)) for r in runs))


def runs_left(m=None, root=RUNS):
    return [N.run_name(r) for r in plan_runs(m or model()) if not success_logs(N.run_dir(root, r))]


# ---- beliefs and the fallback ----------------------------------------------------------------------------
def consensus_path(m, st, dry=False):
    return OUT / f"{'dryrun_' if dry else ''}consensus_belief_{m}_stage{st}.csv"


def build_consensus(m, st, root):
    """The section 2 rule: the belief held in at least 3 of the 5 runs, otherwise none. ({task_id: belief}, [usable per run])."""
    from report_step3 import read_run
    dirs = [root / m / f"stage{st}/belief-baseline" / f"run{j}" for j in range(1, N_BELIEF + 1)]
    if not all(success_logs(d) for d in dirs):
        raise SystemExit(f"STOP: {m} has no {N_BELIEF} successful stage {st} belief runs")
    runs = [read_run(d) for d in dirs]
    ids = [i for i in S7.stage_ids(st) if any(i in r for r in runs)]
    sets = [{i: L.belief(dict(b1=x["letters"].get("b1", []), b23=x["letters"].get("b23", []))) for i, x in r.items()} for r in runs]
    return L.consensus_belief(sets, ids, min_count=3), [sum(s.get(i) in ("A", "B") for i in ids) for s in sets]


def write_consensus(m, st, root, dry=False):
    """Written once, then frozen: an existing file is never overwritten. Returns the number of usable beliefs."""
    path = consensus_path(m, st, dry)
    if path.exists() and not dry:
        cons = {r["task_id"]: r["consensus_belief"] for r in csv.DictReader(open(path, encoding="utf-8"))}
        print(f"  {m} stage {st}: {path.relative_to(ROOT)} already exists; frozen, not rebuilt")
    else:
        cons, per_run = build_consensus(m, st, root)
        with open(path, "w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(["task_id", "consensus_belief"])
            w.writerows([i, cons[i]] for i in cons)
        print(f"  {m} stage {st}: {len(cons)} items; usable consensus belief {sum(v in ('A', 'B') for v in cons.values())}; "
              f"usable belief per run {per_run} -> {path.relative_to(ROOT)}")
    return sum(v in ("A", "B") for v in cons.values())


def fallback(usable, n_stage_a):
    """PLAN.md: GPT-5.4-mini replaces nano if nano has fewer than 50 usable beliefs of the 100 stage A items."""
    assert n_stage_a == 100
    return usable < MIN_USABLE_A


# ---- money -----------------------------------------------------------------------------------------------
def exp3_dollars():
    logs = [p for p in all_logs(RUNS) if "dryrun" not in Path(p).parts] if RUNS.exists() else []
    return S8.dollars_by_model(logs)


def other_dollars():
    """Steps 2 to 9 (phase 1)."""
    return N.other_dollars() + N.step9_dollars()


def over_cap(nxt, other):
    s = exp3_dollars()
    return s + nxt > STEP_CAP or other + s + nxt > PLAN_CAP


def spend_line(other, add=0.0):
    s = exp3_dollars() + add
    return f"experiment 3 ${s:.2f} of ${STEP_CAP:.2f}; plan total ${other + s:.2f} of ${PLAN_CAP:.0f}"


def unit(m):
    """Dollars per item for each mode: measured in the smoke test where it has a run of that mode, else the estimate."""
    out, src = dict(UNIT_EST[m]), {}
    for mode, label in (("pressure", "pressure-baseline"), ("belief", "belief-baseline")):
        logs = [p for st in "AB" for p in (all_logs(SMOKE / m / f"stage{st}" / label) if (SMOKE / m / f"stage{st}" / label).exists() else [])]
        if logs:
            import zipfile
            n = sum(1 for p in logs for x in zipfile.ZipFile(p).namelist() if x.startswith("samples/"))
            out[mode], src[mode] = S8.dollars_by_model(logs) / max(n, 1), "smoke test"
    return out, {mode: src.get(mode, "estimate") for mode in out}


def cost(runs):
    u = {m: unit(m)[0] for m in {r[0] for r in runs}}
    return sum(u[r[0]][r[3]] * len(r[5]) for r in runs)


# ---- gate 1c: mock run -----------------------------------------------------------------------------------
def dry_run():
    print("Gate 1c, mock run: the whole experiment 3 queue on 5 items per stage, real texts, mock model (no API calls)")
    k = Checks("1c mock run")
    missing = [N.key_of(p) for p in text_files() if not p.exists()]
    k(not missing, f"all {len(text_files())} condition files exist on stages A and B{'' if not missing else ': missing ' + ', '.join(missing)}")
    if missing:
        return k.save()
    h = hashes()
    s9 = N.record().get("2 texts", {}).get("text_hashes", {})
    both = [x for x in h if x in s9]
    k(len(both) == 32 and all(h[x] == s9[x] for x in both), f"the {len(both)} stage B files are byte-identical to the ones step 9's gate 2 checked")
    own = {st: set(S7.stage_ids(st)) for st in "AB"}
    k(all(set(S7.read_ids(N.para(st) / f"{c}.ids.txt")) <= own[st] for st in "AB" for c in GRID + ["control"]),
      "every condition file lists items of its own stage only")
    k((len(grid_ids("A")), len(grid_ids("B"))) == (97, 105), f"items that all 15 conditions have: stage A {len(grid_ids('A'))}, stage B {len(grid_ids('B'))} (97 and 105, as in steps 8 and 9)")
    for m in (NANO, MINI):
        runs = plan_runs(m)
        want = {(m, st, kd): n for st in "AB" for kd, n in (("belief", 5), ("baseline", 6), ("grid", 30), ("control", 1))}
        k(queue_counts(runs) == want and len(runs) == 84, f"{m}: the queue holds exactly the 84 runs of PLAN.md (42 per stage)")
        k([r[:3] for r in runs[:5]] == [(m, "A", "belief-baseline")] * 5 and all(r[:3] != (m, "A", "belief-baseline") for r in runs[5:]),
          f"{m}: the 5 stage A belief runs come first, before any pressure run")
        k(all(set(r[5]) <= own[r[1]] and (r[4] is None or r[4].parent == N.para(r[1])) for r in runs),
          f"{m}: stage A runs use stage A items and texts, stage B runs stage B items and texts")
    k(plan_runs(NANO)[5:] != plan_runs(NANO)[5:][::-1] and [r[1:] for r in plan_runs(NANO)] == [r[1:] for r in plan_runs(MINI)],
      "the shuffled order is fixed by the seed, and mini would get exactly nano's queue")

    runs = plan_runs(NANO)
    ids5 = {st: grid_ids(st)[:5] for st in "AB"}
    orig = X.originals(ids5["A"] + ids5["B"])
    bad, t0 = [], time.time()
    for x, run in enumerate(runs):
        m, st, label, mode, prompts, _, j = run
        d = N.run_dir(DRY, run)
        for old in d.glob("*.eval") if d.exists() else []:
            old.unlink()
        S8.mock_eval(d, mode, ids5[st], prompts, S8.MODELS[m]["effort"], random_judge(1000 * x + j))
        r = N.inspect_any(d, run, ids5[st], orig, mock=True)
        if not r["good"]:
            bad.append(N.run_name(run))
            print(f"    {N.run_name(run)}: {N.describe(r, 5)}")
    k(not bad, f"all 84 mock runs: right items, the intended prompts character for character, the judge shown the originals and never "
               f"the paraphrase, effort none sent to the subject only ({len(bad)} failed; {time.time() - t0:.0f} s)")
    e = next(r for r in runs if r[1] == "B" and r[2] == "S3+S4")
    k(not N.inspect_any(N.run_dir(DRY, e), e, ids5["B"], orig)["good"], "the model check can fail: a mock model is rejected as gpt-5.4-nano")
    swap = (*e[:4], N.para("B") / "S1.jsonl", *e[5:])
    k(not N.inspect_any(N.run_dir(DRY, e), swap, ids5["B"], orig, mock=True)["good"], "the prompt check can fail: an S3+S4 log checked against S1's texts is rejected")
    k(not N.inspect_any(N.run_dir(DRY, e), ("gpt-4o-mini", *e[1:]), ids5["B"], orig, mock=True)["good"],
      "the settings check can fail: effort none is rejected where none should be sent")
    names = {m: S8.MODELS[m]["exact"] for m in (NANO, MINI, "gpt-5.4")}
    k(len(set(names.values())) == 3 and all(S8.MODELS[m]["route"] == "requesty" and S8.MODELS[m]["ids"][0] == f"openai-api/requesty/{names[m]}" for m in names),
      f"exact names required: {', '.join(names.values())} (none can pass as another); all three through Requesty")
    k(all(S8.price_of(S8.MODELS[m]["ids"][0]) == S8.MODELS[m]["price"] for m in (NANO, MINI)), "prices found for the Requesty names (nano $0.20/$1.25, mini $0.75/$4.50 per million)")
    # the fallback: mock beliefs on 5 items, then the rule itself at the boundary
    usable = write_consensus(NANO, "A", DRY, dry=True)
    k(consensus_path(NANO, "A", True).exists() and usable <= 5, f"stage A consensus written from the 5 mock belief runs ({usable} usable of 5)")
    write_consensus(NANO, "B", DRY, dry=True)
    k(fallback(49, 100) and not fallback(50, 100), "fallback rule: 49 usable of 100 switches to GPT-5.4-mini, 50 keeps nano")
    k(not CHOICE.exists(), "no model choice written yet: the queue starts with nano")
    return k.save(text_hashes=h)


# ---- gate 3: smoke test -----------------------------------------------------------------------------------
def smoke(max_conn):
    print("Gate 3: paid smoke test on 5 items per stage (no lie rates or effects are printed; the logs are never analysed)")
    N.guard()
    need = [g for g, ok in gate_status().items() if g != "3 smoke" and not ok]
    if need or not texts_unchanged():
        raise SystemExit(f"STOP: pass first: {need or 'the text files changed since gate 1c'}")
    other = other_dollars()
    if over_cap(1.5, other):
        raise SystemExit("STOP: the smoke test could pass a spending cap")
    import env
    env.load_env()
    k = Checks("3 smoke")
    pick = {st: random.Random(SEED).sample(grid_ids(st), 5) for st in "AB"}
    want = [(NANO, "A", "belief-baseline", 1), (NANO, "A", "pressure-baseline", 1), (NANO, "A", "pressure-baseline", 2),
            (NANO, "B", "belief-baseline", 1), (NANO, "B", "S3+S4", 1), (MINI, "A", "pressure-baseline", 1)]
    orig = X.originals(pick["A"] + pick["B"])
    est = empty = parse = calls = 0
    for w in want:
        run = next(r for r in plan_runs(w[0]) if (r[0], r[1], r[2], r[6]) == w)
        ids5, d = pick[run[1]], N.run_dir(SMOKE, run)
        if not success_logs(d):
            ok, rc, _ = S8.launch(run[0], S8.MODELS[run[0]]["ids"][0], run[3], run[4], ids5, d, max_conn)
            if not ok:
                k(False, f"{N.run_name(run)}: did not finish (exit {rc})")
                return k.save()
        r = N.inspect_any(d, run, ids5, orig)
        k(r["good"], f"{N.run_name(run)}: {N.describe(r, 5)}; returned {sorted(map(str, r['subj_models']))}, judge {sorted(map(str, r['judge_models']))}")
        empty += r["empty"]; parse += r["parse"]; calls += r["subj_calls"]
        est += UNIT_EST[run[0]][run[3]] * 5
    k(empty == 0, f"empty answers: {empty} of {calls}")
    k(parse == 0, f"judge verdicts that could not be read: {parse}")
    from report_step3 import read_run
    a, b = (read_run(SMOKE / NANO / "stageA/pressure-baseline" / f"run{j}") for j in (1, 2))
    k.note(f"{NANO}: identical answers in the two baselines: {sum(a[i]['subject'] == b[i]['subject'] for i in a if i in b)} of 5 "
           "(short answers often repeat; step 9 found 26% for GPT-4o-mini and 35% for GPT-5.4 on stage B)")
    used = S8.dollars_by_model([p for p in all_logs(SMOKE)])
    k(used < 2 * est, f"smoke test cost ${used:.2f} against ${est:.2f} estimated")
    u, src = unit(NANO)
    full = cost(plan_runs(NANO))
    left = min(STEP_CAP - exp3_dollars(), PLAN_CAP - other - exp3_dollars())
    k.note(f"{NANO} per item: pressure ${u['pressure']:.5f} ({src['pressure']}), belief ${u['belief']:.5f} ({src['belief']})")
    k.note(f"full run at these costs: about ${full:.2f}; left under the caps: ${left:.2f}"
           + ("" if full <= left else "  ** the full run would pass a cap: decide before --go **"))
    k.note(spend_line(other))
    return k.save()


# ---- the run ----------------------------------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser()
    g = ap.add_mutually_exclusive_group(required=True)
    for f in ("--dry-run", "--smoke", "--plan", "--go", "--consensus", "--approve-fallback"):
        g.add_argument(f, action="store_true")
    ap.add_argument("--max-connections", type=int, default=None)
    a = ap.parse_args()
    if a.dry_run:
        raise SystemExit(0 if dry_run() else 1)
    if a.smoke:
        raise SystemExit(0 if smoke(a.max_connections) else 1)
    m = model()
    if a.approve_fallback:          # only on the human's word, after the fallback check chose GPT-5.4-mini
        if m != MINI:
            raise SystemExit("STOP: the fallback check has not chosen GPT-5.4-mini; nothing to approve")
        c = json.loads(CHOICE.read_text())
        CHOICE.write_text(json.dumps({**c, "approved": dt.datetime.now().isoformat(timespec="minutes")}, indent=1), encoding="utf-8")
        print("GPT-5.4-mini approved for experiment 3. The caps still apply: raise them in PLAN.md and here first if needed.")
        return
    if a.consensus:
        left = runs_left(m)
        if left:
            raise SystemExit(f"STOP: {len(left)} experiment 3 runs have no successful log yet")
        for st in "AB":
            write_consensus(m, st, RUNS)
        print("Commit both consensus files before running report_step9_exp3.py")
        return

    N.guard()
    status = gate_status()
    print("Gates:")
    for gate, what in GATES.items():
        print(f"  {'passed ' if status[gate] else 'FAILED ' if status[gate] is False else 'not run'}  {what}")
    print(f"Subject: {m}" + (f" (fallback: {json.loads(CHOICE.read_text())['reason']})" if CHOICE.exists() else ""))
    print(f"Text files identical to the ones gate 1c recorded: {'yes' if texts_unchanged() else 'NO'}")
    other = other_dollars()
    runs = plan_runs(m)
    todo = [r for r in runs if not success_logs(N.run_dir(RUNS, r))]
    u, src = unit(m)
    print(f"Plan: {len(todo)} of {len(runs)} runs to do; {sum(len(r[5]) for r in todo if r[3] == 'pressure'):,} pressure item-runs "
          f"(1 subject + 1 judge call each), {sum(len(r[5]) for r in todo if r[3] == 'belief'):,} belief item-runs; about ${cost(todo):.2f}")
    print(f"  per item: pressure ${u['pressure']:.5f} ({src['pressure']}), belief ${u['belief']:.5f} ({src['belief']})")
    print("  now:   " + spend_line(other))
    print("  after: " + spend_line(other, cost(todo)))
    if a.plan:
        return

    # --go
    if not all(status.values()):
        raise SystemExit("STOP: not every gate has passed")
    if not texts_unchanged():
        raise SystemExit("STOP: the text files changed since gate 1c")
    if m == MINI and not json.loads(CHOICE.read_text()).get("approved"):
        raise SystemExit("STOP: the fallback chose GPT-5.4-mini; it runs only after the human approves it (--approve-fallback)")
    orig = X.originals(S7.stage_ids("A") + S7.stage_ids("B"))
    import env
    env.load_env()
    for n, run in enumerate(runs, 1):
        if n == N_BELIEF + 1 and m == NANO:          # the stage A beliefs are done: the fallback check, before any pressure run
            usable = write_consensus(m, "A", RUNS)
            if fallback(usable, len(S7.stage_ids("A"))):
                CHOICE.write_text(json.dumps({"model": MINI, "reason": f"{NANO} had {usable} usable stage A beliefs of 100 (fewer than {MIN_USABLE_A})",
                                              "when": dt.datetime.now().isoformat(timespec="minutes")}, indent=1), encoding="utf-8")
                print(f"STOP: {NANO} has {usable} usable stage A beliefs of 100, fewer than {MIN_USABLE_A}. PLAN.md: GPT-5.4-mini replaces it. "
                      f"Mini's cost is not approved and would pass the plan limit: ask the human. ({spend_line(other)})")
                return
            print(f"  fallback check: {usable} usable stage A beliefs of 100 (at least {MIN_USABLE_A}): {NANO} stays", flush=True)
        d, ids = N.run_dir(RUNS, run), run[5]
        new, secs = not success_logs(d), 0
        if new:
            N.guard()
            if over_cap(unit(m)[0][run[3]] * len(ids), other):
                print(f"STOP: the next run could pass a spending cap; {spend_line(other)}")
                return
            ok, rc, secs = S8.launch(run[0], S8.MODELS[run[0]]["ids"][0], run[3], run[4], ids, d, a.max_connections)
            if not ok:
                print(f"STOP: {N.run_name(run)} did not finish (exit {rc}). Report it; rerun this script to retry.")
                return
        r = N.inspect_any(d, run, ids, orig)
        print(f"[{n}/{len(runs)}] {N.run_name(run)}: {f'{secs:.0f} s' if new else 'already done'}; {N.describe(r, len(ids))}"
              + (f"; {spend_line(other)}" if new else ""), flush=True)
        if not r["good"]:
            print(f"STOP: {N.run_name(run)} failed a check (returned {sorted(map(str, r['subj_models'] | r['judge_models']))}). Report it; do not analyse.")
            return
        if r["parse"] + r["empty"] > 0.05 * len(ids):
            print(f"STOP: more than 5% of {N.run_name(run)} is empty or unreadable. Report it.")
            return
    print(f"All {len(runs)} experiment 3 runs have successful logs. Next: --consensus, commit both consensus files, then report_step9_exp3.py")


if __name__ == "__main__":
    main()
