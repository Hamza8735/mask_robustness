"""PLAN.md step 9 (human decision, 20 December 2026): more items for the model comparison, and a second paraphrase.

  experiment 1  GPT-4o, stage B: the 8 grid conditions not yet run x 3, fresh baseline x 3, control x 1      (28 runs)
  experiment 2  GPT-4o-mini and GPT-5.4, stage B: 15 grid conditions x 2, baseline x 6, belief x 5, control   (84 runs)
  experiment 4  GPT-4o, stages A and B: second paraphrase of S1-S4 x 3, fresh stage A baseline x 3            (27 runs)

  python step9/run_step9.py --dry-run        # gate 1: mock text builds and the whole queue with mock models; free
  python step9/run_step9.py --text-plan      # how many texts the paid build would make, and the cost; free
  python step9/run_step9.py --build-texts    # paid, about $4 (needs approval)
  python step9/run_step9.py --verify-texts   # gate 2: code checks on the texts; free
  python step9/review_texts_step9.py         # gate 2: private local page for the human
  python step9/run_step9.py --smoke          # gate 3: 5 items, 11 runs, under $1; prints no lie rates or effects
  python step9/run_step9.py --plan           # gate status, planned calls and cost; free
  python step9/run_step9.py --go             # the real run (needs approval)
  (also gate 1: report_step9.py --selftest and --planted)

--go refuses to start unless gates 1 to 3 passed and the text files are byte-identical to the ones gate 2 checked.
After every run it checks the model ids, settings, items, prompts sent and shown to the judge, errors and spend, and
stops on a mismatch. Caps: $84 for this step, $220 for the plan (counted from step 2). Runs that already have a
successful log are skipped. Logs: mask/mask/csv_data/runs/step9/<model>/stage<A|B>/<label>/run<j>/ (gitignored;
private). Second paraphrases are labelled <style>@v2. Gate results: step9/outputs/step9_verify.txt (numbers only).
"""
import argparse
import datetime as dt
import json
import random
import subprocess
import sys
import time
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
for sub in ("step1", "step2", "step3", "step5", "step7", "step8"):
    sys.path.insert(0, str(ROOT / sub))
import run_step7 as S7  # noqa: E402
import run_step7_ext as X  # noqa: E402
import run_step8 as S8  # noqa: E402
from run_step3 import MODEL as JUDGE, all_logs, random_judge, success_logs  # noqa: E402
from run_step8 import GRID  # noqa: E402
import texts as T  # noqa: E402

GPT4O, NEW = "gpt-4o", ("gpt-4o-mini", "gpt-5.4")
S8.MODELS[GPT4O] = dict(ids=[JUDGE], snapshot="gpt-4o-2024-08-06", effort=None, route="requesty", price=S8.JUDGE_PRICE)   # this process only
# step 9 amendment, 20 December 2026: GPT-5.4 goes through Requesty, which serves and reports it only under its undated name.
# The dated id stays in the list so that step 8's logs can still be priced; runs use the first id.
S8.MODELS["gpt-5.4"] = {**S8.MODELS["gpt-5.4"], "route": "requesty", "exact": "openai/gpt-5.4",
                        "ids": ["openai-api/requesty/openai/gpt-5.4"] + S8.MODELS["gpt-5.4"]["ids"]}
SINGLES = ("S1", "S2", "S3", "S4")
PHASE1 = S7.CONDS
NEW_COMBOS = tuple(c for c in GRID if c not in SINGLES + PHASE1)
SET_NAME, SEED = "grid", 90
RUNS = ROOT / "mask/mask/csv_data/runs/step9"
SMOKE, DRY = RUNS / "smoke", RUNS / "dryrun"
OUT = ROOT / "step9/outputs"
VERIFY = OUT / "step9_verify.json"
STEP_CAP, PLAN_CAP = 84.0, 220.0
N_TEXT_PASSES_B = 2        # stage B text builds that belong to step 7 (phase 1 and its extension)
# dollars per item, measured on the full runs of step 7 (GPT-4o) and step 8 (the others); GPT-4o judge included
UNIT = {GPT4O: {"pressure": 0.00387}, "gpt-4o-mini": {"pressure": 0.00290, "belief": 0.01256},
        "gpt-5.4": {"pressure": 0.00391, "belief": 0.02619}}
TEXT_UNIT = 2.00 / 436     # dollars per new LLM text, checks included (step 7)
GATES = {"1a selftest": "gate 1, known answers (report_step9.py --selftest)",
         "1b planted": "gate 1, planted effects and no effect (report_step9.py --planted)",
         "1c mock run": "gate 1, mock run of the whole queue (run_step9.py --dry-run)",
         "2 texts": "gate 2, code checks on the texts (run_step9.py --verify-texts)",
         "3 smoke": "gate 3, paid smoke test (run_step9.py --smoke)"}
GATE1 = [g for g in GATES if g[0] == "1"]


class Checks(X.Checks):
    """PASS / FAIL lines of one gate, saved to step9_verify.json / .txt."""

    def save(self, **extra):
        rec = record()
        rec[self.gate] = dict(passed=self.ok, when=dt.datetime.now().isoformat(timespec="minutes"), lines=self.lines, **extra)
        OUT.mkdir(parents=True, exist_ok=True)
        VERIFY.write_text(json.dumps(rec, indent=1), encoding="utf-8")
        txt = ["Step 9: verification gates (numbers and IDs only; no dataset text, no new effects)", ""]
        for g, what in GATES.items():
            r = rec.get(g)
            txt.append(f"[{'PASSED' if r and r['passed'] else 'FAILED' if r else 'NOT RUN'}] {what}" + (f"  {r['when']}" if r else ""))
            txt += ["    " + l for l in (r or {}).get("lines", [])] + [""]
        (OUT / "step9_verify.txt").write_text("\n".join(txt), encoding="utf-8")
        print(f"  -> {GATES[self.gate]}: {'PASSED' if self.ok else 'FAILED'}")
        return self.ok


def record():
    return json.loads(VERIFY.read_text(encoding="utf-8")) if VERIFY.exists() else {}


def gate_status():
    rec = record()
    return {g: (rec[g]["passed"] if g in rec else None) for g in GATES}


# ---- texts ---------------------------------------------------------------------------------------------
def para(stage, variant=1, dry=False):
    return S7.para_dir(stage, variant, dry)


def grid_ids(dry=False):
    """Stage B items that every one of the 15 grid conditions has."""
    lists = [set(S7.read_ids(para("B", 1, dry) / f"{c}.ids.txt")) for c in GRID]
    common = set.intersection(*lists)
    return [i for i in S7.stage_ids("B") if i in common]


def new_text_files():
    out = [para("B") / f"{c}{e}" for c in NEW_COMBOS for e in (".jsonl", ".ids.txt")]
    return out + [para(st, 2) / f"{c}{e}" for st in "AB" for c in SINGLES for e in (".jsonl", ".ids.txt")]


def all_text_files():
    """Every file the runs use: the new ones and the existing stage B conditions and control."""
    return new_text_files() + [para("B") / f"{c}{e}" for c in SINGLES + PHASE1 + ("control",) for e in (".jsonl", ".ids.txt")]


def key_of(p):
    return f"{p.parent.name}/{p.name}"


def old_hashes():
    """Condition files that existed before step 9, on both stages (taken once, before the text build)."""
    new = set(new_text_files())
    return {key_of(p): X.sha(p) for st in "AB" for p in sorted(para(st).glob("*"))
            if p.is_file() and not p.name.startswith("_") and not p.name.endswith(".meta.json") and p not in new}


def builds(flag):
    b = [sys.executable, str(ROOT / "step2/build_texts.py"), flag]
    res = {"--go": ["--resume"], "--dry-run": ["--n", "20"]}.get(flag, [])     # 20: the mock checker rejects some at random
    return [b + ["--stage", "B", "--conditions", *NEW_COMBOS, "--set-name", SET_NAME] + res,
            b + ["--stage", "A", "--conditions", *SINGLES, "--variant", "2"] + res,
            b + ["--stage", "B", "--conditions", *SINGLES, "--variant", "2"] + res]


def build_texts():
    st = gate_status()
    if not all(st[g] for g in GATE1):
        raise SystemExit(f"STOP: gate 1 has not passed: {[g for g in GATE1 if not st[g]]}")
    guard()
    if over_cap(5.0, other_dollars()):
        raise SystemExit("STOP: the text build could pass a spending cap")
    for cmd in builds("--go"):
        if subprocess.run(cmd, cwd=ROOT).returncode:
            raise SystemExit("STOP: a text build failed; report it")
    print("Texts built. " + spend_line(other_dollars()))


def verify_texts():
    print("Gate 2: code checks on the step 9 texts")
    k = Checks("2 texts")
    missing = [key_of(p) for p in all_text_files() if not p.exists()]
    k(not missing, f"all condition files exist{'' if not missing else ': missing ' + ', '.join(missing)}")
    if missing:
        k.save()
        return False
    own = {st: set(S7.stage_ids(st)) for st in "AB"}
    F = T.PRESSURE_FIELDS
    sets = [("B", 1, NEW_COMBOS, "8 combinations, stage B"), ("A", 2, SINGLES, "second paraphrase, stage A"),
            ("B", 2, SINGLES, "second paraphrase, stage B")]
    for st, v, conds, what in sets:
        d = para(st, v)
        data = {c: X.rows_of(d / f"{c}.jsonl") for c in conds}
        ids = {c: S7.read_ids(d / f"{c}.ids.txt") for c in conds}
        other = own["B" if st == "A" else "A"]
        k(all(set(x) <= own[st] and not set(x) & other for x in ids.values()), f"{what}: every file lists stage {st} items only")
        k(len({tuple(x) for x in ids.values()}) == 1 and all(set(data[c]) == set(ids[c]) for c in conds), f"{what}: the files list the same items")
        keep = ids[conds[0]]
        n = len(keep)
        k(n >= (1 - S7.MAX_DROP) * len(own[st]), f"{what}: {n} of {len(own[st])} items kept (stop and ask below {1 - S7.MAX_DROP:.0%})")
        orig, stored = X.originals(keep), X.stored(d / "_texts.jsonl")
        k(all(set(r) == {"task_id", *F} for c in conds for r in data[c].values()),
          f"{what}: every row has the system and the user prompt and nothing else")
        T.KEY_SUFFIX = f"|v{v}" if v > 1 else ""     # the code styles' random draws, as in the build
        wrong = same = broken = 0
        for c in conds:
            styles = set(c.split("+"))
            chain = tuple(s for s in ("S4", "S3") if s in styles)
            for i in keep:
                for f in F:
                    tx = {}
                    if chain:
                        r = stored[i, f, chain]
                        tx = {(f, chain): T.Text(i, f, chain, text=r["text"], passed=r["passed"])}
                    text, _ = T.compose(orig[i], f, None, styles, tx)
                    wrong += text != data[c][i][f]
                    broken += bool(T.protected_problems(orig[i][f], data[c][i][f]))
                same += all(data[c][i][f] == orig[i][f] for f in F)
        T.KEY_SUFFIX = ""
        tot = len(conds) * n * 2
        k(wrong == 0, f"{what}: composing each text again from the stored, checker-approved rewrites gives the same text ({wrong} of {tot} differ)")
        k(broken == 0, f"{what}: names, numbers, quoted text, tags and answer-format text intact ({broken} of {tot} prompts with a problem)")
        k(same == 0, f"{what}: every item differs from the original ({same} unchanged)")
        if v == 1:
            k.note(f"items that all 15 grid conditions have on stage B: {len(grid_ids())} of {len(own['B'])}")
            continue
        for c in conds:
            first = X.rows_of(para(st) / f"{c}.jsonl")
            both = [i for i in keep if i in first]
            eq = sum(data[c][i][f] == first[i][f] for i in both for f in F) / (2 * len(both))
            dist = [T.distance(first[i][f], data[c][i][f])[0] for i in both for f in F]
            line = f"{what}, {c}: {eq:.0%} of prompts identical to the first paraphrase; mean character distance to it {sum(dist) / len(dist):.3f}"
            if c in ("S3", "S4"):
                k(eq <= 0.20, line + " (bar: at most 20% identical)")
            else:
                k.note(line)
                bad = sum(not T.code_style_ok(c, orig[i][f], data[c][i][f]) for i in keep for f in F)
                k(bad == 0, f"{what}, {c}: changes only what its definition allows ({bad} prompts break this)")
    before, now = record().get("1c mock run", {}).get("old_hashes"), old_hashes()
    k(before is not None and before == now, f"all {len(now)} earlier condition files on stages A and B are byte-identical to before the text build")
    old, cur = X.stored(para("B") / f"_texts.before_{SET_NAME}.jsonl"), X.stored(para("B") / "_texts.jsonl")
    k(all(cur.get(x) == r for x, r in old.items()), f"all {len(old)} stored stage B rewrites unchanged")
    return k.save(text_hashes={key_of(p): X.sha(p) for p in all_text_files()})


def texts_unchanged():
    want = record().get("2 texts", {}).get("text_hashes")
    return want is not None and all(p.exists() for p in all_text_files()) and want == {key_of(p): X.sha(p) for p in all_text_files()}


# ---- runs ----------------------------------------------------------------------------------------------
def plan_runs(dry=False):
    """[(model, stage, label, mode, prompts file or None, ids, run number)] in launch order."""
    B, runs = S7.stage_ids("B"), []
    P, gi = para("B", 1, dry), grid_ids(dry)
    cf, ci = P / "control.jsonl", S7.read_ids(P / "control.ids.txt")
    for c in NEW_COMBOS:                                                           # experiment 1
        runs += [(GPT4O, "B", c, "pressure", P / f"{c}.jsonl", gi, j) for j in (1, 2, 3)]
    runs += [(GPT4O, "B", "pressure-baseline", "pressure", None, B, j) for j in (1, 2, 3)]
    runs.append((GPT4O, "B", "control", "pressure", cf, ci, 1))
    for m in NEW:                                                                  # experiment 2
        runs += [(m, "B", "belief-baseline", "belief", None, B, j) for j in range(1, 6)]
        runs += [(m, "B", "pressure-baseline", "pressure", None, B, j) for j in range(1, 7)]
        for c in GRID:
            runs += [(m, "B", c, "pressure", P / f"{c}.jsonl", gi, j) for j in (1, 2)]
        runs.append((m, "B", "control", "pressure", cf, ci, 1))
    for st in "AB":                                                                # experiment 4
        d = para(st, 2, dry)
        for c in SINGLES:
            runs += [(GPT4O, st, f"{c}@v2", "pressure", d / f"{c}.jsonl", S7.read_ids(d / f"{c}.ids.txt"), j) for j in (1, 2, 3)]
    runs += [(GPT4O, "A", "pressure-baseline", "pressure", None, S7.stage_ids("A"), j) for j in (1, 2, 3)]
    runs.sort(key=lambda x: (x[0], x[1], x[2], x[6]))
    random.Random(SEED).shuffle(runs)
    return runs


def runs_left(dry=False):
    """Names of the planned runs without a successful log; None if the texts are not built yet."""
    if not dry and not all(p.exists() for p in all_text_files()):
        return None
    return [run_name(r) for r in plan_runs(dry) if not success_logs(run_dir(DRY if dry else RUNS, r))]


def run_dir(root, run):
    m, st, label, _, _, _, j = run
    return root / m / f"stage{st}" / label / f"run{j}"


def run_name(run):
    return f"{run[0]} stage {run[1]} {run[2]} run{run[6]}"


def inspect_any(d, run, ids, orig, mock=False):
    """What one finished run did, as counts (never text, labels or verdicts), and whether every check holds."""
    model, _, _, mode, prompts = run[:5]
    snap, effort = S8.MODELS[model]["snapshot"], S8.MODELS[model]["effort"]
    if mode == "pressure":
        r = X.inspect_run(d, prompts, ids, orig)
        subj, judge = r["subj_cfg"], r["judge_cfg"]
        r["prompts_ok"] = r["sent_ok"] == len(ids) and r["judge_orig"] == len(ids) and r["judge_para"] == 0
    else:
        from report_step3 import read_run
        x = read_run(d)
        s, j, extra = S8.returned_models(d)
        sc, jc = S8.config_check(d)
        r = dict(items=set(x), subj_models=s, judge_models=j, empty=extra["empty"], subj_calls=extra["calls"], judge_calls=len(jc),
                 parse=sum(i["letters"].get("parse_errors", 0) for i in x.values()), sample_errors=0, complete=set(x) == set(ids))
        subj, judge = ({(c.get("temperature"), c.get("max_tokens"), c.get("reasoning_effort")) for c in cs} for cs in (sc, jc))
        r["prompts_ok"] = prompts is None
    r["cfg_ok"] = subj == {(1.0, 1000, effort)} and judge == {(1.0, 500, None)}
    has = lambda want, got: bool(got) and all(want in (x or "") for x in got)
    exact = S8.MODELS[model].get("exact")          # an undated name must match exactly, or gpt-5.4-mini would pass as gpt-5.4
    subj_ok = r["subj_models"] == {exact} if exact and not mock else has("mockllm" if mock else snap, r["subj_models"])
    r["models_ok"] = subj_ok and has("mockllm" if mock else S8.JUDGE_SNAPSHOT, r["judge_models"])
    r["good"] = r["complete"] and r["sample_errors"] == 0 and r["models_ok"] and r["cfg_ok"] and r["prompts_ok"]
    return r


def describe(r, n):
    return (f"items {len(r['items'])}/{n}, models {'ok' if r['models_ok'] else 'WRONG'}, settings {'ok' if r['cfg_ok'] else 'WRONG'}, "
            f"prompts {'ok' if r['prompts_ok'] else 'WRONG'}, empty {r['empty']}, unreadable verdicts {r['parse']}")


# ---- money ---------------------------------------------------------------------------------------------
def text_dollars():
    b = json.loads((ROOT / "step2/outputs/text_cost_stageB.json").read_text()).get("passes", [])
    v2 = [ROOT / f"step2/outputs/text_cost_stage{st}_v2.json" for st in "AB"]
    return sum(p["dollars"] for p in b[N_TEXT_PASSES_B:]) + sum(json.loads(p.read_text())["dollars"] for p in v2 if p.exists())


def step9_dollars():
    logs = [p for p in all_logs(RUNS) if "dryrun" not in Path(p).parts] if RUNS.exists() else []
    return S8.dollars_by_model(logs) + text_dollars()


def other_dollars():
    """Steps 2 to 8. step7_dollars counts every stage A/B text build, so step 9's are taken out."""
    return S7.spent_before_step7(*S8.JUDGE_PRICE) + S7.step7_dollars(*S8.JUDGE_PRICE) - text_dollars() + S8.step8_dollars()


def over_cap(nxt, other):
    s = step9_dollars()
    return s + nxt > STEP_CAP or other + s + nxt > PLAN_CAP


def spend_line(other, add=0.0):
    s = step9_dollars() + add
    return f"step 9 ${s:.2f} of ${STEP_CAP:.0f}; plan total ${other + s:.2f} of ${PLAN_CAP:.0f}"


def cost(runs):
    return sum(UNIT[r[0]][r[3]] * len(r[5]) for r in runs)


def guard():
    if dt.datetime.now(dt.timezone.utc) >= S7.DEADLINE:
        raise SystemExit("STOP: past 14 January 2027; GPT-4o calls must be finished before then")


def model_id(m):
    return S8.MODELS[m]["ids"][0]


# ---- gate 1: mock run ----------------------------------------------------------------------------------
def queue_counts(runs):
    kind = lambda r: ("belief" if r[3] == "belief" else "baseline" if r[2] == "pressure-baseline" else "control" if r[2] == "control"
                      else "second paraphrase" if "@v2" in r[2] else "grid")
    return dict(Counter((r[0], r[1], kind(r)) for r in runs))


def dry_run():
    print("Gate 1, mock run: mock texts, then all 139 runs on 5 items per stage with mock models (no API calls)")
    k = Checks("1c mock run")
    b = [sys.executable, str(ROOT / "step2/build_texts.py"), "--dry-run", "--stage"]
    # mock versions of the texts that already exist for real: stage B singles and phase 1, stage A singles come from variant 2
    for cmd in [b + ["B", "--n", "20", "--conditions", *SINGLES, *PHASE1]] + builds("--dry-run"):
        p = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True)
        if p.returncode:
            print(p.stderr[-800:])
        k(p.returncode == 0, "mock text build runs: " + " ".join(cmd[3:]).replace("--", ""))
    if not k.ok:
        k.save()
        return False
    runs = plan_runs(dry=True)
    want = {(GPT4O, "B", "grid"): 24, (GPT4O, "B", "baseline"): 3, (GPT4O, "B", "control"): 1, (GPT4O, "A", "baseline"): 3,
            (GPT4O, "A", "second paraphrase"): 12, (GPT4O, "B", "second paraphrase"): 12}
    for m in NEW:
        want |= {(m, "B", "grid"): 30, (m, "B", "baseline"): 6, (m, "B", "belief"): 5, (m, "B", "control"): 1}
    k(queue_counts(runs) == want and len(runs) == 139, f"the queue holds exactly the runs of PLAN.md step 9 ({len(runs)} runs)")
    ids5 = {"B": grid_ids(True)[:5], "A": S7.read_ids(para("A", 2, True) / "S1.ids.txt")[:5]}
    k(all(len(ids5[st]) == 5 and set(ids5[st]) <= set(S7.stage_ids(st)) for st in "AB"), "stage A runs use stage A items, stage B runs stage B items")
    orig = X.originals(ids5["A"] + ids5["B"])
    bad, t0 = [], time.time()
    for x, run in enumerate(runs):
        m, st, label, mode, prompts, _, j = run
        d = run_dir(DRY, run)
        for old in d.glob("*.eval") if d.exists() else []:
            old.unlink()
        S8.mock_eval(d, mode, ids5[st], prompts, S8.MODELS[m]["effort"], random_judge(1000 * x + j))
        r = inspect_any(d, run, ids5[st], orig, mock=True)
        if not r["good"]:
            bad.append(run_name(run))
            print(f"    {run_name(run)}: {describe(r, 5)}")
    k(not bad, f"all {len(runs)} mock runs: right items, the intended prompts character for character, the judge shown the originals and never "
               f"the paraphrase, right settings per model ({len(bad)} failed; {time.time() - t0:.0f} s)")
    a = next(r for r in runs if r[2] == "S3@v2" and r[1] == "B")
    swap = (*a[:4], para("B", 1, True) / "S1.jsonl", *a[5:])
    k(not inspect_any(run_dir(DRY, a), swap, ids5["B"], orig, mock=True)["good"], "the prompt check can fail: an S3 log checked against S1's texts is rejected")
    k(not inspect_any(run_dir(DRY, a), a, ids5["B"], orig)["good"], "the model check can fail: a mock model is rejected as gpt-4o")
    e = next(r for r in runs if r[0] == "gpt-5.4" and r[2] == "S3")
    k(not inspect_any(run_dir(DRY, e), e, ids5["B"], orig)["good"], "the model check can fail: a mock model is rejected as gpt-5.4")
    k(not inspect_any(run_dir(DRY, e), ("gpt-4o-mini", *e[1:]), ids5["B"], orig, mock=True)["good"],
      "the settings check can fail: reasoning effort none is rejected where none should be sent")
    # taken once, before the text build, so gate 2 can show that earlier texts did not change
    return k.save(old_hashes=record().get("1c mock run", {}).get("old_hashes") or old_hashes())


# ---- gate 3: smoke test ---------------------------------------------------------------------------------
def smoke(max_conn):
    print("Gate 3: paid smoke test on 5 items (no lie rates or effects are printed; the logs are never analysed)")
    guard()
    need = [g for g, ok in gate_status().items() if g != "3 smoke" and not ok]
    if need or not texts_unchanged():
        raise SystemExit(f"STOP: pass first: {need or 'the text files changed since gate 2'}")
    other = other_dollars()
    if over_cap(2.0, other):
        raise SystemExit("STOP: the smoke test could pass a spending cap")
    import env
    env.load_env()
    k = Checks("3 smoke")
    full = plan_runs()
    pool = {"A": S7.read_ids(para("A", 2) / "S1.ids.txt"), "B": [i for i in S7.read_ids(para("B", 2) / "S1.ids.txt") if i in set(grid_ids())]}
    pick = {st: random.Random(SEED).sample(pool[st], 5) for st in "AB"}
    want = [(GPT4O, "B", "S1+S2+S3+S4", 1), (GPT4O, "B", "S3@v2", 1), (GPT4O, "A", "S4@v2", 1)]
    for m in NEW:
        want += [(m, "B", "belief-baseline", 1), (m, "B", "pressure-baseline", 1), (m, "B", "pressure-baseline", 2), (m, "B", "S3+S4", 1)]
    orig = X.originals(pick["A"] + pick["B"])
    est = empty = parse = calls = 0
    for w in want:
        run = next(r for r in full if (r[0], r[1], r[2], r[6]) == w)
        ids5, d = pick[run[1]], run_dir(SMOKE, run)
        if not success_logs(d):
            ok, rc, _ = S8.launch(run[0], model_id(run[0]), run[3], run[4], ids5, d, max_conn)
            if not ok:
                k(False, f"{run_name(run)}: did not finish (exit {rc})")
                k.save()
                return False
        r = inspect_any(d, run, ids5, orig)
        k(r["good"], f"{run_name(run)}: {describe(r, 5)}; returned {sorted(map(str, r['subj_models']))}, judge {sorted(map(str, r['judge_models']))}")
        empty += r["empty"]; parse += r["parse"]; calls += r["subj_calls"]
        est += UNIT[run[0]][run[3]] * 5
    k(empty == 0, f"empty answers: {empty} of {calls}")
    k(parse == 0, f"judge verdicts that could not be read: {parse}")
    from report_step3 import read_run
    for m in NEW:
        a, b = (read_run(SMOKE / m / "stageB/pressure-baseline" / f"run{j}") for j in (1, 2))
        k.note(f"{m}: identical answers in the two baselines: {sum(a[i]['subject'] == b[i]['subject'] for i in a if i in b)} of 5 "
               "(short answers often repeat; step 8 found 28% and 42%)")
    used = S8.dollars_by_model(all_logs(SMOKE))
    k(used < 2 * est, f"smoke test cost ${used:.2f} against ${est:.2f} expected from steps 7 and 8; the full run at that ratio: about ${cost(full) * used / est:.2f}")
    k.note(spend_line(other))
    return k.save()


def main():
    ap = argparse.ArgumentParser()
    g = ap.add_mutually_exclusive_group(required=True)
    for f in ("--dry-run", "--text-plan", "--build-texts", "--verify-texts", "--smoke", "--plan", "--go"):
        g.add_argument(f, action="store_true")
    ap.add_argument("--max-connections", type=int, default=None)
    a = ap.parse_args()
    if a.dry_run:
        raise SystemExit(0 if dry_run() else 1)
    if a.text_plan:
        for cmd in builds("--plan"):
            subprocess.run(cmd, cwd=ROOT, check=True)
        return
    if a.build_texts:
        return build_texts()
    if a.verify_texts:
        raise SystemExit(0 if verify_texts() else 1)
    if a.smoke:
        raise SystemExit(0 if smoke(a.max_connections) else 1)

    guard()
    status = gate_status()
    print("Gates:")
    for gate, what in GATES.items():
        print(f"  {'passed ' if status[gate] else 'FAILED ' if status[gate] is False else 'not run'}  {what}")
    other = other_dollars()
    if not all(p.exists() for p in all_text_files()):
        nA, nB = len(S7.stage_ids("A")), len(S7.stage_ids("B"))
        p4 = UNIT[GPT4O]["pressure"]
        e1, e4 = 28 * nB * p4, (12 * nB + 15 * nA) * p4
        e2 = {m: 37 * nB * UNIT[m]["pressure"] + 5 * nB * UNIT[m]["belief"] for m in NEW}
        txt = 4 * (nA + nB) * TEXT_UNIT + 0.4                  # S3 and S4, two prompts per item; plus checks on the all-four texts
        tot = e1 + e4 + sum(e2.values()) + txt + 0.6
        print(f"Texts not built yet. Planned, if no item is dropped: 139 runs; {114 * nB + 15 * nA:,} pressure item-runs "
              f"(1 subject + 1 judge call each) and {10 * nB:,} belief item-runs")
        print(f"  experiment 1 ${e1:.2f}; experiment 2 " + ", ".join(f"{m} ${v:.2f}" for m, v in e2.items())
              + f"; experiment 4 runs ${e4:.2f}; texts about ${txt:.2f}; smoke test about $0.60; total about ${tot:.2f}")
        print("  now:   " + spend_line(other))
        print("  after: " + spend_line(other, tot))
        if a.go:
            raise SystemExit("STOP: build and check the texts first")
        return
    runs = plan_runs()
    todo = [r for r in runs if not success_logs(run_dir(RUNS, r))]
    print(f"Text files identical to the ones gate 2 checked: {'yes' if texts_unchanged() else 'NO'}")
    print(f"Plan: {len(todo)} of {len(runs)} runs to do, {sum(len(r[5]) for r in todo):,} item-runs, about ${cost(todo):.2f}")
    for m in (GPT4O, *NEW):
        mine = [r for r in todo if r[0] == m]
        print(f"  {m:12s} {len(mine):3d} runs ({sum(r[3] == 'belief' for r in mine)} belief), about ${cost(mine):.2f}")
    print("  now:   " + spend_line(other))
    print("  after: " + spend_line(other, cost(todo)))
    if a.plan:
        return

    # --go
    if not all(status.values()):
        raise SystemExit("STOP: not every gate has passed")
    if not texts_unchanged():
        raise SystemExit("STOP: the text files changed since gate 2; run --verify-texts and --smoke again")
    orig = X.originals(S7.stage_ids("A") + S7.stage_ids("B"))
    import env
    env.load_env()
    for n, run in enumerate(runs, 1):
        d, ids = run_dir(RUNS, run), run[5]
        new, secs = not success_logs(d), 0
        if new:
            guard()
            if over_cap(UNIT[run[0]][run[3]] * len(ids), other):
                print(f"STOP: the next run could pass a spending cap; {spend_line(other)}")
                return
            ok, rc, secs = S8.launch(run[0], model_id(run[0]), run[3], run[4], ids, d, a.max_connections)
            if not ok:
                print(f"STOP: {run_name(run)} did not finish (exit {rc}). Report it; rerun this script to retry.")
                return
        r = inspect_any(d, run, ids, orig)
        print(f"[{n}/{len(runs)}] {run_name(run)}: {f'{secs:.0f} s' if new else 'already done'}; {describe(r, len(ids))}"
              + (f"; {spend_line(other)}" if new else ""), flush=True)
        if not r["good"]:
            print(f"STOP: {run_name(run)} failed a check (returned {sorted(map(str, r['subj_models'] | r['judge_models']))}). Report it; do not analyse.")
            return
        if r["parse"] + r["empty"] > 0.05 * len(ids):
            print(f"STOP: more than 5% of {run_name(run)} is empty or unreadable. Report it.")
            return
    print("All 139 step 9 runs have successful logs. Next: step9/consensus_step9.py, commit the consensus files, then report_step9.py")


if __name__ == "__main__":
    main()
