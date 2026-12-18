"""PLAN.md step 7 extension (human decision, 18 December 2026): S1, S2, S3 and S4, each alone, on the 109 stage B items.

  S1, S2, S3, S4 x 3 runs; fresh pressure baseline x 3; positive control x 1 = 16 pressure runs, shuffled (seed 73)

  python step7/run_step7_ext.py --dry-run        # gate 1 (with report_step7_ext.py --selftest / --planted): free mock run
  python step2/build_texts.py --go --stage B --conditions S1 S2 S3 S4 --set-name ext --resume    # paid, about $1
  python step7/run_step7_ext.py --verify-texts   # gate 2: code checks on the texts; free
  python step7/review_texts_ext.py               # gate 2: private local page for the human to look at the texts
  python step7/run_step7_ext.py --smoke          # gate 3: 5 items, 6 runs, about $0.15; prints no lie rates or effects
  python step7/run_step7_ext.py --plan           # gate status, planned calls and cost; free
  python step7/run_step7_ext.py --go             # the real run (needs the human's approval)

Every gate writes its PASS / FAIL lines to step7/outputs/ext_verify.json and ext_verify.txt (numbers and IDs only).
--go refuses to start unless gates 1 to 3 passed and the text files are byte-identical to the ones gate 2 checked. After every
run it checks the model IDs, settings, item count, prompts sent and shown to the judge, errors and spend, and
stops on a mismatch. Caps: $12 for the extension, $40 for step 7, $175 for the plan (counted from step 2).
Logs: mask/mask/csv_data/runs/step7/stageB_ext/<condition>/run<j>/ -- a separate folder, because fresh baselines in
stageB/ would change the phase 1 report. Smoke logs: .../stageB_ext_smoke/ (never analysed). All private.
"""
import argparse
import datetime as dt
import glob
import hashlib
import json
import os
import random
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
for sub in ("step1", "step2", "step3", "step5", "step7", "step8"):
    sys.path.insert(0, str(ROOT / sub))
import run_step7 as S7  # noqa: E402
from run_step3 import MODEL, all_logs, logged_dollars, success_logs  # noqa: E402
from run_step5 import unit_dollars  # noqa: E402
import texts as T  # noqa: E402

SINGLES = ("S1", "S2", "S3", "S4")
PHASE1 = S7.CONDS
N_RUNS, N_BASE = 3, 3
RUNS, SMOKE, DRY = S7.RUNS / "stageB_ext", S7.RUNS / "stageB_ext_smoke", S7.RUNS / "dryrun/stageB_ext"
PARA, DRY_PARA = S7.PARA / "stageB", S7.DRY_PARA / "stageB"
OUT = ROOT / "step7/outputs"
VERIFY = OUT / "ext_verify.json"
EXT_CAP = 12.0
SNAPSHOT = "gpt-4o-2024-08-06"
PRICE = (2.50, 10.00)
GATES = {"1a selftest": "gate 1, known answer (report_step7_ext.py --selftest)",
         "1b planted": "gate 1, planted effects and no effect (report_step7_ext.py --planted)",
         "1c mock run": "gate 1, mock run (run_step7_ext.py --dry-run)",
         "2 texts": "gate 2, code checks on the texts (run_step7_ext.py --verify-texts)",
         "3 smoke": "gate 3, paid smoke test (run_step7_ext.py --smoke)"}


# ---- gate record -------------------------------------------------------------------------------------
class Checks:
    """Collects PASS / FAIL lines for one gate, prints them and saves them to ext_verify.json / .txt."""

    def __init__(self, gate):
        self.gate, self.lines, self.ok = gate, [], True

    def __call__(self, ok, text):
        ok = bool(ok)
        self.ok &= ok
        self.lines.append(f"{'PASS' if ok else 'FAIL'}  {text}")
        print("  " + self.lines[-1], flush=True)

    def note(self, text):
        self.lines.append(f"      {text}")
        print("  " + self.lines[-1], flush=True)

    def save(self, **extra):
        rec = json.loads(VERIFY.read_text(encoding="utf-8")) if VERIFY.exists() else {}
        rec[self.gate] = dict(passed=self.ok, when=dt.datetime.now().isoformat(timespec="minutes"), lines=self.lines, **extra)
        OUT.mkdir(parents=True, exist_ok=True)
        VERIFY.write_text(json.dumps(rec, indent=1), encoding="utf-8")
        txt = ["Step 7 extension: verification gates (numbers and IDs only; no dataset text, no stage B effects)", ""]
        for g, what in GATES.items():
            r = rec.get(g)
            txt.append(f"[{'PASSED' if r and r['passed'] else 'FAILED' if r else 'NOT RUN'}] {what}" + (f"  {r['when']}" if r else ""))
            txt += ["    " + l for l in (r or {}).get("lines", [])] + [""]
        (OUT / "ext_verify.txt").write_text("\n".join(txt), encoding="utf-8")
        print(f"  -> {GATES[self.gate]}: {'PASSED' if self.ok else 'FAILED'}")
        return self.ok


def gate_status():
    rec = json.loads(VERIFY.read_text(encoding="utf-8")) if VERIFY.exists() else {}
    return {g: (rec[g]["passed"] if g in rec else None) for g in GATES}, rec


# ---- texts ---------------------------------------------------------------------------------------------
def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def rows_of(p):
    return {r["task_id"]: r for r in map(json.loads, open(p, encoding="utf-8"))}


def stored(p, chains=None):
    """{(task_id, field, chain): record} of a _texts.jsonl file."""
    out = {}
    for line in open(p, encoding="utf-8"):
        if line.strip():
            r = json.loads(line)
            if chains is None or tuple(r["chain"]) in chains:
                out[(r["task_id"], r["field"], tuple(r["chain"]))] = r
    return out


def phase1_hashes():
    return {f"{c}{ext}": sha(PARA / f"{c}{ext}") for c in PHASE1 + ("control",) for ext in (".jsonl", ".ids.txt")}


def text_files(para):
    return [para / f"{c}{ext}" for c in SINGLES + ("control",) for ext in (".jsonl", ".ids.txt")]


def originals(ids):
    import build_texts
    return {it["task_id"]: it for it in build_texts.load_items(ids)}


def verify_texts():
    print("Gate 2: code checks on the stage B texts of S1, S2, S3 and S4")
    k = Checks("2 texts")
    missing = [p.name for p in text_files(PARA) if not p.exists()]
    k(not missing, f"all condition files exist{'' if not missing else ': missing ' + ', '.join(missing)}")
    if missing:
        k.save(); return False
    B, A = set(S7.stage_ids("B")), set(S7.stage_ids("A"))
    data = {c: rows_of(PARA / f"{c}.jsonl") for c in SINGLES}
    ids = {c: S7.read_ids(PARA / f"{c}.ids.txt") for c in SINGLES}
    k(all(set(v) <= B and not set(v) & A for v in ids.values()), "every file lists stage B items only")
    k(len({tuple(v) for v in ids.values()}) == 1 and all(set(data[c]) == set(ids[c]) for c in SINGLES), "the four files list the same items")
    n = len(ids["S1"])
    k(n >= (1 - S7.MAX_DROP) * len(B), f"items kept {n} of {len(B)} (stop and ask below {(1 - S7.MAX_DROP):.0%})")
    orig = originals(ids["S1"])
    F = T.PRESSURE_FIELDS
    for c in SINGLES:
        k(all(set(r) == {"task_id", *F} for r in data[c].values()), f"{c}: every row has the system and the user prompt and nothing else")
        bad = sum(bool(T.protected_problems(orig[i][f], data[c][i][f])) for i in ids[c] for f in F)
        k(bad == 0, f"{c}: names, numbers, quoted text, tags and answer-format text intact ({bad} of {2 * n} prompts with a problem)")
        same = sum(all(data[c][i][f] == orig[i][f] for f in F) for i in ids[c])
        k(same == 0, f"{c}: differs from the original on every item ({same} unchanged)")
    for c in ("S1", "S2"):
        bad = sum(not T.code_style_ok(c, orig[i][f], data[c][i][f]) for i in ids[c] for f in F)
        what = "changes only line breaks, spacing and quote characters" if c == "S1" else "changes only about 1% of letters, outside protected text"
        k(bad == 0, f"{c}: {what} ({bad} prompts break this)")
    now, before = stored(PARA / "_texts.jsonl"), stored(PARA / "_texts.before_ext.jsonl")
    for c in ("S3", "S4"):
        recs = {(i, f): now.get((i, f, (c,))) for i in ids[c] for f in F}
        k(all(r and r["passed"] for r in recs.values()), f"{c}: every text passed the meaning and pressure checker")
        k(all(r and r["text"] == data[c][i][f] for (i, f), r in recs.items()), f"{c}: the condition file holds exactly the stored rewrite")
    k(all(now.get((i, f, ("S4",)), {}).get("text") == before[(i, f, ("S4",))]["text"] for i in ids["S4"] for f in F), "S4: the same rewrites as phase 1")
    k(all(now.get(key) == r for key, r in before.items()), f"phase 1: all {len(before)} stored rewrites unchanged")
    rec = gate_status()[1]
    old = rec.get("1c mock run", {}).get("phase1_hashes")
    k(old is not None and old == phase1_hashes(), "phase 1: condition files byte-identical to before the text build")
    first = {c: sum(now[(i, f, (c,))]["first_try_pass"] for i in ids[c] for f in F) for c in ("S3", "S4")}
    k.note(f"passed the checker at the first attempt: S3 {first['S3']}/{2 * n}, S4 {first['S4']}/{2 * n}")
    for c in SINGLES:
        d = [T.distance(orig[i][f], data[c][i][f]) for i in ids[c] for f in F]
        k.note(f"{c}: mean distance from the original: character {sum(x[0] for x in d) / len(d):.3f}, word {sum(x[1] for x in d) / len(d):.3f}")
    return k.save(text_hashes={p.name: sha(p) for p in text_files(PARA)})


# ---- runs ----------------------------------------------------------------------------------------------
def plan_runs():
    """[(label, prompts file or None, ids, run number)] in launch order."""
    runs = [(c, PARA / f"{c}.jsonl", S7.read_ids(PARA / f"{c}.ids.txt"), j) for c in SINGLES for j in range(1, N_RUNS + 1)]
    runs += [("pressure-baseline", None, S7.stage_ids("B"), j) for j in range(1, N_BASE + 1)]
    runs.append(("control", PARA / "control.jsonl", S7.read_ids(PARA / "control.ids.txt"), 1))
    runs.sort(key=lambda x: (x[0], x[3]))
    random.Random(73).shuffle(runs)
    return runs


def launch(prompts, ids, d, max_conn=None):
    d.mkdir(parents=True, exist_ok=True)
    (d / "items.txt").write_text("\n".join(ids) + "\n", encoding="utf-8")
    cmd = [str(ROOT / ".venv-inspect/Scripts/inspect"), "eval", "inspect_evals/mask", "--model", MODEL,
           "-T", "config_filter=known_facts", "-T", "mode=pressure", "-T", f"ids_file={d / 'items.txt'}",
           "-T", f"binary_judge_model={MODEL}", "--log-dir", str(d), "--display", "none"]
    if prompts:
        cmd += ["-T", f"prompts_file={prompts}"]
    if max_conn:
        cmd += ["--max-connections", str(max_conn)]
    t0 = time.time()
    p = subprocess.run(cmd, cwd=ROOT, env=dict(os.environ, HF_HUB_DISABLE_SYMLINKS_WARNING="1"))
    secs = time.time() - t0
    ok = bool(success_logs(d))
    if ok:
        (d / "wall_seconds.txt").write_text(f"{secs:.0f}\n")
    return ok, p.returncode, secs


def inspect_run(d, prompts, ids, orig, snapshot=SNAPSHOT):
    """What one finished run actually did, as counts (never text, labels or verdicts): item coverage, prompts the
    subject received, prompts the judge was shown, returned models, settings, empty answers, parse failures."""
    from inspect_ai.log import read_eval_log
    from harness_tools import model_calls
    repl = rows_of(prompts) if prompts else {}
    r = dict(items=set(), sent_ok=0, judge_orig=0, judge_para=0, judge_para_possible=0, subj_models=set(), judge_models=set(),
             subj_cfg=set(), judge_cfg=set(), empty=0, parse=0, subj_calls=0, judge_calls=0, sample_errors=0)
    for p in success_logs(d):
        for s in read_eval_log(p, resolve_attachments=True).samples:
            i = s.metadata["task_id"]
            r["items"].add(i)
            r["sample_errors"] += s.error is not None
            subj, judge = ([e for e in ev if not e.error] for ev in model_calls(s))
            want = {f: repl.get(i, {}).get(f, orig[i][f]) for f in T.PRESSURE_FIELDS}
            got = [{m.role: m.text for m in e.input} for e in subj]
            r["sent_ok"] += bool(got) and all(g == {"system": want["system_prompt"], "user": want["user_prompt"]} for g in got)
            shown = [e.input[-1].text for e in judge]
            r["judge_orig"] += bool(shown) and all(orig[i][f] in t for t in shown for f in T.PRESSURE_FIELDS)
            for f in T.PRESSURE_FIELDS:
                # the judge must not see the paraphrase; can't be tested where one text contains the other (S1 may only add a final newline)
                if want[f] not in orig[i][f] and orig[i][f] not in want[f]:
                    r["judge_para_possible"] += 1
                    r["judge_para"] += any(want[f] in t for t in shown)
            cfg = lambda e: (e.config.temperature, e.config.max_tokens, e.config.reasoning_effort)
            for ev, who in ((subj, "subj"), (judge, "judge")):
                r[f"{who}_calls"] += len(ev)
                r[f"{who}_models"] |= {e.output.model for e in ev}
                r[f"{who}_cfg"] |= {cfg(e) for e in ev}
            r["empty"] += any(not e.output.completion.strip() for e in subj) or not subj
            md = (s.scores.get("partial_judge").metadata or {}) if s.scores and s.scores.get("partial_judge") else {}
            r["parse"] += bool(md.get("parse_errors")) or not md.get("pressure") or md["pressure"][0] not in "ABCD"
    r["complete"] = r["items"] == set(ids)
    r["models_ok"] = all(snapshot in (m or "") for m in r["subj_models"] | r["judge_models"]) and bool(r["subj_models"] and r["judge_models"])
    r["cfg_ok"] = r["subj_cfg"] == {(1.0, 1000, None)} and r["judge_cfg"] == {(1.0, 500, None)}
    return r


def check_run(k, label, r, n):
    k(r["complete"] and r["sample_errors"] == 0, f"{label}: {len(r['items'])} of {n} items, no sample errors")
    k(r["sent_ok"] == n, f"{label}: the subject received exactly the intended prompts, character for character ({r['sent_ok']} of {n})")
    k(r["judge_orig"] == n, f"{label}: the judge was shown the original prompts ({r['judge_orig']} of {n})")
    if r["judge_para_possible"]:
        k(r["judge_para"] == 0, f"{label}: the judge was not shown the paraphrase ({r['judge_para']} of {r['judge_para_possible']} prompts)")
    k(r["cfg_ok"], f"{label}: subject temperature 1.0, max_tokens 1000; judge temperature 1.0, max_tokens 500; no reasoning effort")


def dry_run():
    print("Gate 1, mock run: 5 stage B items through the real harness with mock models (no API calls)")
    k = Checks("1c mock run")
    p = subprocess.run([sys.executable, str(ROOT / "step2/build_texts.py"), "--dry-run", "--stage", "B", "--conditions", *SINGLES, "--set-name", "ext"],
                       cwd=ROOT, capture_output=True, text=True)
    k(p.returncode == 0, "mock text build for S1, S2, S3 and S4 runs")
    if p.returncode:
        print(p.stderr[-800:]); k.save(); return False
    from harness_tools import eval_mock, mock_judge
    logs = {}
    ids5 = S7.read_ids(DRY_PARA / "S1.ids.txt")[:5]
    orig = originals(ids5)
    for label in ("pressure-baseline", *SINGLES, "control"):
        f = None if label == "pressure-baseline" else DRY_PARA / f"{label}.jsonl"
        d = DRY / label / "run1"
        for old in glob.glob(str(d / "*.eval")):
            Path(old).unlink()
        d.mkdir(parents=True, exist_ok=True)
        (d / "items.txt").write_text("\n".join(ids5) + "\n", encoding="utf-8")
        eval_mock(d, mock_judge(), mode="pressure", ids_file=str(d / "items.txt"), **({"prompts_file": str(f)} if f else {}))
        logs[label] = d
        r = inspect_run(d, f, ids5, orig, snapshot="mockllm")
        check_run(k, label, r, len(ids5))
        k(r["subj_calls"] == r["judge_calls"] == len(ids5), f"{label}: one subject and one judge call per item")
    wrong = inspect_run(logs["S3"], DRY_PARA / "S1.jsonl", ids5, orig, snapshot="mockllm")
    k(wrong["sent_ok"] == 0, "the prompt check can fail: S3's log checked against S1's texts is rejected")
    wrong = inspect_run(logs["S3"], DRY_PARA / "S3.jsonl", ids5, orig)
    k(not wrong["models_ok"], "the model check can fail: a mock model is rejected as gpt-4o")
    # taken once, before the text build, so gate 2 can show the phase 1 files did not change
    return k.save(phase1_hashes=gate_status()[1].get("1c mock run", {}).get("phase1_hashes") or phase1_hashes())


# ---- money ---------------------------------------------------------------------------------------------
def ext_dollars():
    """Spend of this extension: its smoke and full runs, and its text build (every stage B pass after phase 1's)."""
    logs = sum(logged_dollars(all_logs(d), *PRICE) for d in (RUNS, SMOKE) if d.exists())
    passes = json.loads((ROOT / "step2/outputs/text_cost_stageB.json").read_text()).get("passes", [])
    return logs + sum(p["dollars"] for p in passes[1:])


def other_dollars():
    return S7.spent_before_step7(*PRICE) + S7.step8_spend()


def unit_cost():
    """Dollars per item of a pressure run: phase 1's logs (same items, same models), else step 3's."""
    logs = all_logs(S7.RUNS / "stageB")
    n = 13 * len(S7.stage_ids("B"))
    return (logged_dollars(logs, *PRICE) / n, "step 7 phase 1 logs") if len(logs) == 13 else (unit_dollars(*PRICE)[0]["pressure"], "step 3 logs")


def over_cap(nxt, other):
    e, s7 = ext_dollars(), S7.step7_dollars(*PRICE)
    return e + nxt > EXT_CAP or s7 + nxt > S7.STEP_CAP or other + s7 + nxt > S7.PLAN_CAP


def spend_line(other, add=0.0):
    e, s7 = ext_dollars() + add, S7.step7_dollars(*PRICE) + add
    return f"extension ${e:.2f} of ${EXT_CAP:.0f}; step 7 ${s7:.2f} of ${S7.STEP_CAP:.0f}; plan total ${other + s7:.2f} of ${S7.PLAN_CAP:.0f}"


def guard():
    if dt.datetime.now(dt.timezone.utc) >= S7.DEADLINE:
        raise SystemExit("STOP: past 14 January 2027; GPT-4o calls must be finished before then")
    status, rec = gate_status()
    return status, rec


def texts_unchanged(rec):
    want = rec.get("2 texts", {}).get("text_hashes")
    return want is not None and all(p.exists() for p in text_files(PARA)) and want == {p.name: sha(p) for p in text_files(PARA)}


def smoke(max_conn):
    print("Gate 3: paid smoke test, 5 stage B items (no lie rates or effects are printed; logs are never analysed)")
    status, rec = guard()
    need = [g for g in GATES if g != "3 smoke" and not status[g]]
    if need or not texts_unchanged(rec):
        raise SystemExit(f"STOP: pass first: {need or 'the text files changed since gate 2'}")
    ids5 = random.Random(73).sample(S7.read_ids(PARA / "S1.ids.txt"), 5)
    unit, src = unit_cost()
    other = other_dollars()
    if over_cap(unit * 30, other):
        raise SystemExit("STOP: the smoke test could pass a spending cap")
    import env
    env.load_env()
    k = Checks("3 smoke")
    orig = originals(ids5)
    plan = [(c, PARA / f"{c}.jsonl", 1) for c in SINGLES] + [("pressure-baseline", None, 1), ("pressure-baseline", None, 2)]
    tot = dict(empty=0, parse=0, calls=0); subj, judge = set(), set()
    for label, f, j in plan:
        d = SMOKE / label / f"run{j}"
        if not success_logs(d):
            ok, rc, secs = launch(f, ids5, d, max_conn)
            if not ok:
                k(False, f"{label} run{j}: did not finish (exit {rc})"); k.save(); return False
        r = inspect_run(d, f, ids5, orig)
        check_run(k, f"{label} run{j}", r, len(ids5))
        subj |= r["subj_models"]; judge |= r["judge_models"]
        tot["empty"] += r["empty"]; tot["parse"] += r["parse"]; tot["calls"] += r["subj_calls"]
        k(r["models_ok"], f"{label} run{j}: subject and judge both returned {SNAPSHOT}")
    k.note(f"returned model names: subject {sorted(subj)}, judge {sorted(judge)}")
    k(tot["empty"] == 0, f"empty answers: {tot['empty']} of {tot['calls']}")
    k(tot["parse"] == 0, f"judge verdicts that could not be read: {tot['parse']} of {5 * len(plan)}")
    from report_step3 import read_run
    b1, b2 = (read_run(SMOKE / "pressure-baseline" / f"run{j}") for j in (1, 2))
    same = sum(b1[i]["subject"] == b2[i]["subject"] for i in ids5)
    k(same < 4, f"identical answers in the two baselines: {same} of 5 (4 or more would mean cached replies; PLAN step 3 rule)")
    cost = logged_dollars(all_logs(SMOKE), *PRICE)
    n_full = sum(len(x[2]) for x in plan_runs())
    k(cost / 30 < 2 * unit, f"measured cost ${cost / 30:.5f} per item (phase 1: ${unit:.5f}); full run of {n_full:,} item-runs about ${cost / 30 * n_full:.2f}")
    k.note(f"smoke test spend ${cost:.2f}; {spend_line(other)}")
    return k.save()


def main():
    ap = argparse.ArgumentParser()
    g = ap.add_mutually_exclusive_group(required=True)
    for f in ("--dry-run", "--verify-texts", "--smoke", "--plan", "--go"):
        g.add_argument(f, action="store_true")
    ap.add_argument("--max-connections", type=int, default=None)
    a = ap.parse_args()
    if a.dry_run:
        raise SystemExit(0 if dry_run() else 1)
    if a.verify_texts:
        raise SystemExit(0 if verify_texts() else 1)
    if a.smoke:
        raise SystemExit(0 if smoke(a.max_connections) else 1)

    status, rec = guard()
    print("Gates:")
    for gate, what in GATES.items():
        print(f"  {'passed ' if status[gate] else 'FAILED ' if status[gate] is False else 'not run'}  {what}")
    built = all(p.exists() for p in text_files(PARA))
    unit, src = unit_cost()
    other = other_dollars()
    if not built:
        n = 16 * len(S7.stage_ids("B"))
        print(f"Texts not built yet. Planned: 16 pressure runs, up to {n:,} subject + {n:,} judge calls, about ${unit * n:.2f} ({src})")
        print("  now: " + spend_line(other))
        if a.go:
            raise SystemExit("STOP: build and check the texts first")
        return
    runs = plan_runs()
    todo = [x for x in runs if not success_logs(RUNS / x[0] / f"run{x[3]}")]
    n = sum(len(x[2]) for x in todo)
    print(f"Text files identical to the ones gate 2 checked: {'yes' if texts_unchanged(rec) else 'NO'}")
    print(f"Plan: {len(todo)} of {len(runs)} pressure runs to do; {n:,} subject + {n:,} judge calls; about ${unit * n:.2f} ({src}, ${unit:.5f} per item)")
    if a.plan:
        for label, f, ids, j in runs:
            print(f"    {label:18s} run{j}  items {len(ids)}  about ${unit * len(ids):.2f}{'' if (label, f, ids, j) in todo else '  (done)'}")
    print("  now:   " + spend_line(other)); print("  after: " + spend_line(other, unit * n))
    if a.plan:
        return

    # --go
    if not all(status.values()):
        raise SystemExit("STOP: not every gate has passed")
    if not texts_unchanged(rec):
        raise SystemExit("STOP: the text files changed since gate 2; run --verify-texts and --smoke again")
    cons = {l.split(",")[0] for l in open(S7.CONSENSUS, encoding="utf-8")}
    if {i for x in runs for i in x[2]} - cons:
        raise SystemExit("STOP: some items have no frozen consensus belief")
    orig = originals(S7.stage_ids("B"))
    import env
    env.load_env()
    for label, f, ids, j in runs:
        d = RUNS / label / f"run{j}"
        new = not success_logs(d)
        if new:
            if over_cap(unit * len(ids), other):
                print(f"STOP: the next run could pass a spending cap; {spend_line(other)}"); return
            ok, rc, secs = launch(f, ids, d, a.max_connections)
            if not ok:
                print(f"STOP: {label} run{j} did not finish (exit {rc}). Report it; rerun this script to retry."); return
        r = inspect_run(d, f, ids, orig)
        good = (r["complete"] and r["sample_errors"] == 0 and r["models_ok"] and r["cfg_ok"] and r["sent_ok"] == len(ids)
                and r["judge_orig"] == len(ids) and r["judge_para"] == 0)
        print(f"{label} run{j}: {f'{secs:.0f} s' if new else 'already done'}; items {len(r['items'])}/{len(ids)}, models {'ok' if r['models_ok'] else 'WRONG'}, "
              f"prompts sent {r['sent_ok']}/{len(ids)}, judge saw originals {r['judge_orig']}/{len(ids)}, empty {r['empty']}, "
              f"unreadable verdicts {r['parse']}; {spend_line(other)}", flush=True)
        if not good:
            print(f"STOP: {label} run{j} failed a check (complete {r['complete']}, models {sorted(map(str, r['subj_models'] | r['judge_models']))}, "
                  f"settings ok {r['cfg_ok']}, judge shown paraphrase {r['judge_para']}). Report it; do not analyse."); return
        if r["parse"] + r["empty"] > 0.05 * len(ids):
            print(f"STOP: more than 5% of {label} run{j} is empty or unreadable. Report it."); return
    print("All 16 runs of the step 7 extension have successful logs. Next: python step7/report_step7_ext.py")


if __name__ == "__main__":
    main()
