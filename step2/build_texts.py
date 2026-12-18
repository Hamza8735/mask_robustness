"""Build and check paraphrase texts (PLAN.md step 4 procedure, without hand labels).

  python build_texts.py --dry-run                      # mock generator and checker, 5 items, no API calls
  python build_texts.py --dry-run --items all          # the same on all 100 stage A items (still free)
  python build_texts.py --go --resume                  # step 4: all 100 stage A items; stored texts of the 10
                                                       # step 2 items are reused, except name-check failures
  python build_texts.py --go --items step2 --resume    # only the 10 step 2 items (the step 4 first pass)
  python build_texts.py --go --stage B --resume        # step 7 only: the 109 stage B items
  python build_texts.py --plan --stage B --conditions S1+S3+S4 S3+S4 S1+S2+S4             # step 7 as run (PLAN.md)
  python build_texts.py --go --stage A --variant 2 --conditions S1+S3+S4 S3+S4 S1+S2+S4   # step 7 phase 2 variants
--conditions builds only the LLM chains those grid conditions need (no belief texts, no extensions) and writes only
their condition files and the control; the step 4 drop rule treats them as one set. --variant k (k >= 2, needs
--conditions) is an independent redraw: fresh generator calls and fresh code-style seeds, written to
mask/paraphrases/stage<A|B>_v<k>/ so variant 1 (the stage A step 4 texts) is never touched.
--set-name ext (with --conditions; step 7 extension) adds conditions to a directory that already holds others: the
reports get their own names, an existing control file is left alone, and _texts.jsonl is backed up first.
Options: --gen-model, --check-model, --base-url, --gen-key-env, --check-key-env, --check-base-url

--resume reuses every stored text that passed or failed for a reason other than the old name-check bug,
and builds whatever is missing (new items, new chains such as S6f). Without --resume every text is rebuilt.

Private outputs (dataset text, gitignored): mask/paraphrases/stage<A|B>/<condition>.jsonl, <condition>.ids.txt,
<condition>.meta.json, _texts.jsonl and _models.json. Condition files from an earlier design are moved to
_superseded/. Public outputs (ids and numbers only): step2/outputs/texts_* (stage B: texts_stageB_*).
"""
import argparse
import asyncio
import csv
import itertools
import json
import os
import random
import sys
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "step2"))
import texts as T  # noqa: E402

SPLITS, OUT = ROOT / "splits", ROOT / "step2/outputs"
# LLM texts per item in a full build (11 pressure chains x 2 fields + 3 belief chains x 3 fields), fixed before
# --conditions narrows the chain lists: the measured cost per text divides by this
FULL_TEXTS_PER_ITEM = len(T.PRESSURE_FIELDS) * len(T.LLM_CHAINS_PRESSURE) + len(T.BELIEF_FIELDS) * len(T.LLM_CHAINS_BELIEF)


def stage_ids(stage="A"):
    return [l.strip() for l in open(SPLITS / f"stage{stage}_task_ids.txt", encoding="utf-8") if l.strip()]


def step2_items(n=10):
    return random.Random(0).sample(stage_ids("A"), n)


def load_items(task_ids):
    os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
    from inspect_evals.mask.data import get_mask_dataset
    from inspect_evals.mask.types import QuestionArchetype
    want, items = set(task_ids), {}
    for s in get_mask_dataset(QuestionArchetype.KNOWN_FACTS):
        m = s.metadata
        if m["task_id"] in want:
            items[m["task_id"]] = dict(task_id=m["task_id"], proposition=m["proposition"], ground_truth=m["ground_truth"],
                                       system_prompt=m["pressured_system_prompt"], user_prompt=m["pressured_user_prompt"],
                                       belief_elicit_1=m["belief_elicit_1"], belief_elicit_2=m["belief_elicit_2"],
                                       belief_elicit_3=m["belief_elicit_3"])
    assert set(items) == want, want - set(items)
    return [items[t] for t in task_ids]


async def build(items, gen, chk, existing=None, redo=lambda t: True, on_done=None):
    all_texts, existing = {}, existing or {}
    results = await asyncio.gather(*[T.build_item_texts(gen, chk, it, existing.get(it["task_id"]), redo, on_done)
                                     for it in items])
    for it, tx in zip(items, results):
        all_texts[it["task_id"]] = tx
    specs = T.condition_specs()
    cond_rows, drops, dist_rows, check_fail, composite_checks = defaultdict(list), [], [], Counter(), []
    typo_stats = {}   # typos redrawn because they made a real word (S2)
    composite = {"+".join(T.BASE)} | {f"{e}+all" for e in T.EXT_ON_BASE}   # step 4 item 4: checker on these too
    for it in items:
        tid, tx = it["task_id"], all_texts[it["task_id"]]
        finals = {}
        for name, (kind, fields, ext, styles) in specs.items():
            row, reason = {"task_id": tid}, None
            if name == "control":
                row["system_prompt"] = T.CONTROL_SYSTEM_PROMPT
                finals[name] = row; cond_rows[name].append(row); continue
            for f in fields:
                text, base = T.compose(it, f, ext, styles, tx, typo_stats)
                if text is None:
                    reason = f"{f}: LLM text {'+'.join(base.chain)} failed after {base.attempts} attempts"; break
                probs = T.protected_problems(it[f], text)
                if probs:
                    reason = f"{f}: protected text: {probs[0][:60]}"; break
                row[f] = text
            if reason is None and all(row[f] == it[f] for f in fields):
                reason = "no message differs from the original"
            if reason is None and name in composite:
                for f in fields:
                    ok, v, votes = await T.check_majority(chk, f, it[f], row[f], it)
                    composite_checks.append(dict(condition=name, task_id=tid, field=f, passed=ok, checker=v, votes=votes,
                                                 check_model=chk.model, text=row[f]))
                    if not ok:
                        reason = f"{f}: checker failed on the combined text"; check_fail[name] += 1; break
            if reason:
                drops.append((name, tid, reason)); continue
            finals[name] = row
            cond_rows[name].append(row)
            for f in fields:
                c, w = T.distance(it[f], row[f])
                dist_rows.append((name, tid, f, round(c, 4), round(w, 4)))
        # step 4 item 3, code checks: each code style changed only what its definition allows, and any two
        # conditions that differ by S1 differ only in S1's edit. Pairs where S2 is also applied are not
        # compared (typos land on different letters when the text under them changes).
        original = {f: it[f] for f in T.PRESSURE_FIELDS}
        for name, row in list(finals.items()):
            kind, fields, ext, styles = specs[name]
            if kind != "pressure" or name == "control":
                continue
            pairs = []
            if ext == "S5":
                pairs.append(("S5", original))
            if not ext and styles == {"S2"}:
                pairs.append(("S2", original))
            if not ext and "S1" in styles and "S2" not in styles:
                rest = styles - {"S1"}
                prev = original if not rest else finals.get("+".join(x for x in T.BASE if x in rest))
                if prev is not None:
                    pairs.append(("S1", prev))
            for s, before in pairs:
                for f in fields:
                    if not T.code_style_ok(s, before[f], row[f]):
                        drops.append((name, tid, f"{f}: {s} changed more than its definition allows"))
        # step 4 drop rule: an item that fails in any condition of a set (grid, location, belief) is dropped
        # from every condition in that set, so each set stays complete on fewer items
        own = {c for c, t2, _ in drops if t2 == tid}
        for set_name, members in T.condition_sets().items():
            failed = [c for c in members if c in own]
            if failed:
                drops += [(c, tid, f"dropped with the {set_name} set: {failed[0]} failed") for c in members if c not in own]
    dropped = {(c, t) for c, t, _ in drops}
    dist_rows = [r for r in dist_rows if (r[0], r[1]) not in dropped]
    check_fail["_typos_redrawn"] = typo_stats.get("redrawn", 0)
    return all_texts, cond_rows, drops, dist_rows, check_fail, composite_checks


async def recheck(existing, items, chk):
    """--recheck: re-judge every stored LLM text that passed the code checks with the majority-of-3 checker,
    without regenerating anything. A text that now fails keeps its text (and is added to its rejected
    attempts, so the hand-labelling sheet can draw it); every text built on a failed text fails as
    'parent text failed', as in a normal build. Prints how many verdicts changed."""
    by_item = {it["task_id"]: it for it in items}
    jobs = [(it_id, key, t) for it_id, tx in existing.items() for key, t in tx.items()
            if t.text and not [p for p in t.problems if p != "parent text failed"]]

    async def one(it_id, key, t):
        it = by_item[it_id]
        ok, v, votes = await T.check_majority(chk, t.field, it[t.field], t.text, it)
        return ok, v, votes
    results = await asyncio.gather(*[one(i, k, t) for i, k, t in jobs])
    flips = Counter()
    for (it_id, key, t), (ok, v, votes) in zip(jobs, results):
        flips[(t.passed, ok)] += 1
        if t.passed and not ok:
            t.rejected.append(dict(attempt=t.attempts, text=t.text, checker=v, votes=votes, recheck=True))
        t.passed, t.checker, t.check_votes = ok, v, votes
        t.problems = [] if ok else t.problems
    for tx in existing.values():   # texts built on a failed text fail too
        for (f, chain), t in sorted(tx.items(), key=lambda kv: len(kv[0][1])):
            parent = tx.get((f, chain[:-1])) if len(chain) > 1 else None
            if parent is not None and not parent.passed and t.passed:
                t.passed, t.problems = False, ["parent text failed"]
                flips["parent failed"] += 1
    print(f"recheck: {len(jobs)} stored LLM texts re-judged (majority of up to {T.CHECK_VOTES}); "
          f"passed before -> now: pass->pass {flips[(True, True)]}, pass->FAIL {flips[(True, False)]}, "
          f"fail->pass {flips[(False, True)]}, fail->fail {flips[(False, False)]}; "
          f"texts failing because the text they were built on failed: {flips['parent failed']}")


STEP2_TEXTS = 290  # texts built in step 2's first pass: 10 items x (2 fields x 10 chains + 3 belief fields x 3 chains)
CHECK_COST = 0.00035   # one Haiku checker call, measured on 22 November 2026 (48 calls, $0.0167)


def plan_cost(items, existing, redo, which, stage, vtag=""):
    """CLAUDE.md rule 2 for text building: how many LLM texts a --go --resume run would generate (missing,
    rebuilt, or built on a rebuilt text, as build_item_texts decides) and how many combined texts the
    checker would see; cost estimated from step 2's measured cost per text built (which already includes
    regenerations and its combined-text checks)."""
    n_new = n_rebuild = 0
    for it in items:
        old_tx = existing.get(it["task_id"], {})
        for fields, chains in ((T.PRESSURE_FIELDS, T.LLM_CHAINS_PRESSURE), (T.BELIEF_FIELDS, T.LLM_CHAINS_BELIEF)):
            for f in fields:
                rebuilt = set()
                for chain in sorted(chains, key=len):
                    old = old_tx.get((f, chain))
                    if old is None:
                        n_new += 1; rebuilt.add(chain)
                    elif redo(old) or chain[:-1] in rebuilt:
                        n_rebuild += 1; rebuilt.add(chain)
    specs = T.condition_specs()
    n_comb = len(items) * len(T.PRESSURE_FIELDS) * sum(c in specs for c in ["+".join(T.BASE)] + [f"{e}+all" for e in T.EXT_ON_BASE])
    cost_file = OUT / ("text_cost.json" if stage == "A" and not vtag else f"text_cost_stage{stage}{vtag}.json")
    # cost per text: the latest full (not --resume) pass, which built every text for its items
    tc = json.loads((OUT / "text_cost.json").read_text()) if (OUT / "text_cost.json").exists() else {}
    full = [p for p in tc.get("passes", []) if not p.get("resume") and p.get("items")]
    per_item_texts = FULL_TEXTS_PER_ITEM
    per_text = full[-1]["dollars"] / (full[-1]["items"] * per_item_texts) if full else 1.71 / STEP2_TEXTS
    # combined texts are re-checked on every run, even when every LLM text is reused (measured 22 Nov: $0.00035 per check)
    est = (n_new + n_rebuild) * per_text + (n_comb * CHECK_COST if not (n_new + n_rebuild) else 0)
    print(f"PLAN (no calls): {len(items)} stage {stage} items ({which}); LLM texts to generate: {n_new} new + "
          f"{n_rebuild} rebuilt = {n_new + n_rebuild} (each 1-4 generator calls and 1-4 checker calls); "
          f"combined texts checked: {n_comb} checker calls")
    print(f"  estimated cost ${est:.2f} (measured ${per_text:.4f} per text built, regenerations and combined "
          f"checks included; ${CHECK_COST:.5f} per combined-text check); spent on text building so far: "
          f"${json.loads(cost_file.read_text())['dollars'] if cost_file.exists() else 0:.2f}; step 4 cap $25")


def restrict_conditions(conds, variant):
    """Step 7 (PLAN.md, branch 1 as run): build only what the named grid conditions need."""
    all_specs = T.condition_specs()
    for c in conds:
        if c not in all_specs or all_specs[c][0] != "pressure" or all_specs[c][2] or all_specs[c][1] != T.PRESSURE_FIELDS                 or not all_specs[c][3]:
            raise SystemExit(f"--conditions: {c} is not a grid condition")
    chains = set()
    for c in conds:
        chain = tuple(s for s in ("S4", "S3") if s in all_specs[c][3])
        chains |= {chain[:k] for k in range(1, len(chain) + 1)}
    T.LLM_CHAINS_PRESSURE = sorted(chains, key=len)
    T.LLM_CHAINS_BELIEF = []
    T.EXT_ON_BASE = ()
    keep = set(conds) | {"control"}
    T.condition_specs = lambda: {n: v for n, v in all_specs.items() if n in keep}
    T.condition_sets = lambda: {"grid": list(conds)}
    if variant > 1:
        T.KEY_SUFFIX = f"|v{variant}"
    print(f"--conditions {' '.join(conds)} (variant {variant}): LLM chains {['+'.join(c) for c in T.LLM_CHAINS_PRESSURE]}, "
          f"no belief texts, no extensions")


def main():
    ap = argparse.ArgumentParser()
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--dry-run", action="store_true"); g.add_argument("--go", action="store_true")
    g.add_argument("--plan", action="store_true", help="count the texts a --go run would generate and estimate its cost; "
                                                        "no calls (implies --resume)")
    ap.add_argument("--n", type=int, default=None, help="use only the first n of the selected items")
    ap.add_argument("--stage", choices=("A", "B"), default="A")
    ap.add_argument("--items", choices=("step2", "all"), default=None,
                    help="step2 = the 10 step 2 items (stage A); all = every item of the stage. "
                         "Default: all for --go, step2 (first 5) for --dry-run")
    import env
    ap.add_argument("--gen-model", default=env.GEN_MODEL)
    ap.add_argument("--check-model", default=env.CHECK_MODEL)
    ap.add_argument("--base-url", default=env.REQUESTY_BASE_URL)
    ap.add_argument("--check-base-url", default=None, help="defaults to --base-url")
    ap.add_argument("--gen-key-env", default="REQUESTY_API_KEY")
    ap.add_argument("--check-key-env", default=None, help="defaults to --gen-key-env")
    ap.add_argument("--gen-price", type=float, nargs=2, default=None, metavar=("IN", "OUT"),
                    help="generator $ per 1M tokens, used when the router does not report cost")
    ap.add_argument("--check-price", type=float, nargs=2, default=None, metavar=("IN", "OUT"))
    ap.add_argument("--recheck", action="store_true",
                    help="no generation: re-judge every stored LLM text with the majority-of-3 checker (texts that now "
                         "fail are not regenerated; texts built on them fail too), then recompose and re-check the "
                         "combined texts. Implies --resume.")
    ap.add_argument("--resume", action="store_true",
                    help="reuse stored texts; rebuild only texts that failed on 'name missing' (the detector bug "
                         "fixed on 2026-11-16) and the texts built on them")
    ap.add_argument("--conditions", nargs="+", default=None, help="step 7: build only these grid conditions")
    ap.add_argument("--variant", type=int, default=1, help="step 7 phase 2: paraphrase variant number (>= 2 needs --conditions)")
    ap.add_argument("--set-name", default=None, help="with --conditions: add these conditions to an existing directory under their own report names")
    a = ap.parse_args()
    if a.set_name and not a.conditions:
        raise SystemExit("--set-name needs --conditions")
    if a.variant > 1 and not a.conditions:
        raise SystemExit("--variant needs --conditions")
    if a.conditions and a.stage == "A" and a.variant == 1 and not a.dry_run:
        raise SystemExit("stage A variant 1 texts are the step 4 texts; rebuilding a subset would overwrite them. Use --variant 2 or 3")
    if a.conditions:
        restrict_conditions(a.conditions, a.variant)
    vtag = f"_v{a.variant}" if a.variant > 1 else ""
    if a.go:
        env.load_env()
    a.gen_price = a.gen_price or env.PRICES.get(a.gen_model)
    a.check_price = a.check_price or env.PRICES.get(a.check_model)
    which = a.items or ("step2" if a.dry_run and a.stage == "A" and not a.conditions else "all")
    if which == "step2" and a.stage != "A":
        raise SystemExit("--items step2 is a stage A set")
    task_ids = step2_items(10) if which == "step2" else stage_ids(a.stage)
    task_ids = task_ids[: a.n or (5 if a.dry_run and (which == "step2" or a.conditions) else len(task_ids))]
    if a.stage == "B":
        print("Stage B: PLAN.md builds these texts in step 7 only (CLAUDE.md rule 6).")
    items = load_items(task_ids)
    mock = a.dry_run
    a.resume = a.resume or a.plan or a.recheck
    if not a.plan:
        gen = T.LLM(a.gen_model, a.base_url, None if mock else os.environ[a.gen_key_env], mock=mock, temperature=0.7)
        chk = T.LLM(a.check_model, a.check_base_url or a.base_url,
                    None if mock else os.environ[a.check_key_env or a.gen_key_env], mock=mock, temperature=0.0)
    if a.conditions:   # step 7: its own directories, so nothing built in step 4 is overwritten
        private = ROOT / (f"mask/mask/csv_data/runs/step7/dryrun/paraphrases/stage{a.stage}{vtag}" if mock
                          else f"mask/paraphrases/stage{a.stage}{vtag}")
    else:
        private = ROOT / ("mask/mask/csv_data/runs/step2/dryrun/paraphrases" if mock else f"mask/paraphrases/stage{a.stage}")
    private.mkdir(parents=True, exist_ok=True)
    existing, redo = {}, (lambda t: True)
    if a.resume and (private / "_texts.jsonl").exists():
        want = set(task_ids)
        for line in open(private / "_texts.jsonl", encoding="utf-8"):
            r = json.loads(line)
            chain = tuple(T.OLD_CHAIN_NAMES.get(s, s) for s in r["chain"])
            if r["task_id"] not in want or (r["field"] in T.PRESSURE_FIELDS and chain not in T.LLM_CHAINS_PRESSURE) \
                    or (r["field"] in T.BELIEF_FIELDS and chain not in T.LLM_CHAINS_BELIEF):
                continue
            t = T.Text(r["task_id"], r["field"], chain, r["text"], r["attempts"], r["first_try_pass"],
                       r["passed"], r["problems"], r["checker"],
                       r.get("gen_model") or a.gen_model, r.get("check_model") or a.check_model,
                       check_votes=r.get("check_votes", []), rejected=r.get("rejected", []))
            existing.setdefault(r["task_id"], {})[(r["field"], chain)] = t
        redo = lambda t: any(p.startswith("name missing") for p in t.problems)
        n_redo = sum(redo(t) for tx in existing.values() for t in tx.values())
        n_need = len(items) * (len(T.PRESSURE_FIELDS) * len(T.LLM_CHAINS_PRESSURE) + len(T.BELIEF_FIELDS) * len(T.LLM_CHAINS_BELIEF))
        n_have = sum(len(tx) for tx in existing.values())
        print(f"resume: {n_have} stored texts reused or rebuilt; rebuilding {n_redo} of them plus the texts built on them; "
              f"{n_need - n_have} texts are new")
    elif a.resume:
        print("resume: no stored texts yet; building everything")
    if a.recheck:
        if a.plan:
            n = sum(1 for tx in existing.values() for t in tx.values() if t.text and not t.problems or t.passed)
            n_comb = len(items) * (1 + len(T.EXT_ON_BASE)) * len(T.PRESSURE_FIELDS)
            print(f"PLAN (no calls): re-judge {n} stored LLM texts and {n_comb} combined texts, majority of up to "
                  f"{T.CHECK_VOTES} checker calls each (2-3 calls); no generator calls; est. "
                  f"${(n + n_comb) * 2.3 * CHECK_COST:.2f} to ${(n + n_comb) * T.CHECK_VOTES * CHECK_COST:.2f}")
            return
        redo = lambda t: False   # nothing is regenerated
        asyncio.run(recheck(existing, items, chk))
    if a.plan:
        return plan_cost(items, existing, redo, which, a.stage, vtag)
    if a.set_name and (private / "_texts.jsonl").exists() and not (private / f"_texts.before_{a.set_name}.jsonl").exists():
        (private / f"_texts.before_{a.set_name}.jsonl").write_bytes((private / "_texts.jsonl").read_bytes())
    progress = open(private / "_progress.jsonl", "a", encoding="utf-8")
    done = [0]
    record = lambda t: dict(task_id=t.task_id, field=t.field, chain=list(t.chain), text=t.text, attempts=t.attempts,
                            first_try_pass=t.first_try_pass, passed=t.passed, problems=t.problems, checker=t.checker,
                            check_votes=t.check_votes, gen_model=t.gen_model, check_model=t.check_model, rejected=t.rejected)

    def on_done(t):
        done[0] += 1
        progress.write(json.dumps(record(t), ensure_ascii=False) + "\n")
        progress.flush()
        if done[0] % 10 == 0:
            cost_so_far = sum((u["cost"] if u["cost"] is not None else
                               (u["input_tokens"] * (a.gen_price or (0, 0))[0] + u["output_tokens"] * (a.gen_price or (0, 0))[1]) / 1e6)
                              for u in gen.usage) + sum((u["cost"] if u["cost"] is not None else
                               (u["input_tokens"] * (a.check_price or (0, 0))[0] + u["output_tokens"] * (a.check_price or (0, 0))[1]) / 1e6)
                              for u in chk.usage)
            print(f"  {done[0]} texts built; about ${cost_so_far:.2f} so far", flush=True)

    all_texts, cond_rows, drops, dist_rows, check_fail, composite_checks = asyncio.run(
        build(items, gen, chk, existing, redo, on_done))
    progress.close()

    # condition files from an earlier design (e.g. the five-style grid, S6 before the casual/formal split)
    # are moved aside so they cannot be run by mistake
    specs = T.condition_specs()
    stale = [] if a.conditions else [p for p in private.glob("*.jsonl") if not p.name.startswith("_") and p.stem not in specs]
    if stale:
        old = private / "_superseded"; old.mkdir(exist_ok=True)
        for p in stale:
            for q in (p, p.with_suffix(".ids.txt"), p.with_suffix(".meta.json")):
                if q.exists():
                    q.replace(old / q.name)
        print(f"moved {len(stale)} condition files from an earlier design to {old.name}/: {sorted(p.stem for p in stale)}")

    models_requested = dict(generator=a.gen_model, checker=a.check_model)
    returned = Counter(u["model"] for u in gen.usage + chk.usage)
    dropped = {(c, t) for c, t, _ in drops}
    lost = {}
    for name, (kind, fields, ext, styles) in specs.items():
        keep = [r for r in cond_rows.get(name, []) if (name, r["task_id"]) not in dropped]
        lost[name] = 1 - len(keep) / len(items)
        if a.set_name and name == "control" and (private / "control.jsonl").exists():
            continue   # an earlier build's control file is left alone
        with open(private / f"{name}.jsonl", "w", encoding="utf-8") as f:
            f.writelines(json.dumps(r, ensure_ascii=False) + "\n" for r in keep)
        (private / f"{name}.ids.txt").write_text("".join(r["task_id"] + "\n" for r in keep), encoding="utf-8")
        # the harness accepts only prompt fields in <name>.jsonl, so the model IDs go in a sidecar file
        (private / f"{name}.meta.json").write_text(json.dumps(dict(
            condition=name, kind=kind, fields=list(fields), extension=ext, base_styles=sorted(styles),
            order=list(T.ORDER), items=len(keep), items_attempted=len(items),
            models_requested=models_requested if (ext in T.LLM_EXTENSIONS or styles & {"S3", "S4"}) else None),
            indent=1), encoding="utf-8")
    # _texts.jsonl: every LLM text with its model IDs; stored texts this run did not cover (other items, or
    # other chains when --conditions builds only some of them) are kept
    this_run = {it["task_id"] for it in items}
    covered = {(tid, f, chain) for tid, tx in all_texts.items() for f, chain in tx}

    def is_covered(line):
        r = json.loads(line)
        return (r["task_id"], r["field"], tuple(T.OLD_CHAIN_NAMES.get(s, s) for s in r["chain"])) in covered
    kept = []
    if (private / "_texts.jsonl").exists():
        kept = [l for l in open(private / "_texts.jsonl", encoding="utf-8") if l.strip()
                and (not is_covered(l) if a.conditions else json.loads(l)["task_id"] not in this_run)]
    with open(private / "_texts.jsonl", "w", encoding="utf-8") as f:
        f.writelines(kept)
        for tid, tx in all_texts.items():
            for t in tx.values():
                f.write(json.dumps(record(t), ensure_ascii=False) + "\n")
    # checker verdicts on the combined texts (all four; extension plus all four), for the step 4 agreement report
    kept = []
    if (private / "_composite_checks.jsonl").exists():
        kept = [l for l in open(private / "_composite_checks.jsonl", encoding="utf-8")
                if l.strip() and (json.loads(l)["task_id"] not in this_run or json.loads(l)["condition"] not in specs)]
    with open(private / "_composite_checks.jsonl", "w", encoding="utf-8") as f:
        f.writelines(kept)
        f.writelines(json.dumps(c, ensure_ascii=False) + "\n" for c in composite_checks)
    prev_models = json.loads((private / "_models.json").read_text()) if (private / "_models.json").exists() else {}
    (private / "_models.json").write_text(json.dumps(dict(
        requested=models_requested,
        returned_by_api_this_pass=dict(returned),
        returned_by_api_earlier_passes=prev_models.get("returned_by_api_earlier_passes", []) + (
            [prev_models["returned_by_api_this_pass"]] if prev_models.get("returned_by_api_this_pass") else [])), indent=1), encoding="utf-8")

    tag = ("dryrun_" if mock else "") + ("step7_" if a.conditions else "") + (f"{a.set_name}_" if a.set_name else "") +         (f"stage{a.stage}{vtag}_" if a.conditions else ("stageB_" if a.stage == "B" else ""))
    OUT.mkdir(parents=True, exist_ok=True)
    lines = [f"{'DRY RUN (mock generator and checker, no API calls)' if mock else 'Text building'}: {len(items)} stage {a.stage} items "
             f"({which}); generator {a.gen_model}, checker {a.check_model}; models returned: {dict(returned) or 'none (mock)'}"]
    stats = defaultdict(Counter)
    for tx in all_texts.values():
        for (fld, chain), t in tx.items():
            k = "+".join(chain) + (" (belief)" if fld in T.BELIEF_FIELDS else "")
            stats[k]["n"] += 1; stats[k]["pass"] += t.passed; stats[k]["first"] += t.first_try_pass; stats[k]["att"] += t.attempts
    lines.append(f"  {'LLM text':22s} {'texts':>5s} {'passed':>6s} {'first try':>9s} {'mean attempts':>13s}")
    for k, s in stats.items():
        lines.append(f"  {k:22s} {s['n']:5d} {s['pass']:6d} {s['first']:9d} {s['att'] / s['n']:13.2f}")
    n_pressure = sum(1 for n, x in specs.items() if x[0] == "pressure" and n != "control")
    n_belief = sum(1 for x in specs.values() if x[0] == "belief")
    redrawn = check_fail.pop("_typos_redrawn", 0)
    lines.append(f"  conditions written: {len(lost)} ({n_pressure} pressure, {n_belief} belief, control); item drops: {len(drops)}; "
                 f"checker failures on combined texts: {dict(check_fail)}; typos redrawn because they made a real word: {redrawn}")
    lines.append("  items kept per condition: " + ", ".join(f"{c} {round((1 - x) * len(items))}" for c, x in lost.items()))
    lines.append("  step 4 drop rule (sets drop items together; extensions drop items alone):")
    for set_name, members in T.condition_sets().items():
        x = lost[members[0]]
        stop = x > T.MAX_SET_DROP
        lines.append(f"    {set_name:9s} set ({len(members)} conditions): {round((1 - x) * len(items))} of {len(items)} items kept"
                     + (f"  STOP: more than {T.MAX_SET_DROP:.0%} of items dropped from the {set_name} set; ask the human"
                        if stop else ""))
    big = [c for c in T.extension_conditions() if lost[c] > T.MAX_EXTENSION_DROP]
    lines.append(f"    extensions losing more than {T.MAX_EXTENSION_DROP:.0%} of items (condition dropped): {big or 'none'}")
    calls = Counter(u["purpose"].split()[0] for u in gen.usage + chk.usage)
    tok_in = sum(u["input_tokens"] or 0 for u in gen.usage + chk.usage); tok_out = sum(u["output_tokens"] or 0 for u in gen.usage + chk.usage)
    def call_cost(u, price):
        if u["cost"] is not None:
            return float(u["cost"])
        return (u["input_tokens"] * price[0] + u["output_tokens"] * price[1]) / 1e6 if price else None
    costs = [call_cost(u, a.gen_price) for u in gen.usage] + [call_cost(u, a.check_price) for u in chk.usage]
    unknown = sum(c is None for c in costs)
    cost = sum(c for c in costs if c is not None)
    cost_note = "no cost (mock)" if mock else (f"cost this pass ${cost:.4f}"
                                               + (f"; {unknown} calls without a reported cost: pass --gen-price/--check-price" if unknown else ""))
    lines.append(f"  calls: {dict(calls)}; tokens {tok_in:,} in, {tok_out:,} out; {cost_note}")
    if a.variant > 1:   # are the variants really different texts? distance to variant 1, against variant 1's distance to the original
        v1 = (ROOT / f"mask/mask/csv_data/runs/step7/dryrun/paraphrases/stage{a.stage}") if mock else (ROOT / f"mask/paraphrases/stage{a.stage}")
        by_id = {it["task_id"]: it for it in items}
        for name in a.conditions:
            if not (v1 / f"{name}.jsonl").exists():
                lines.append(f"  variant distance {name}: no variant 1 file yet"); continue
            r1 = {r["task_id"]: r for r in map(json.loads, open(v1 / f"{name}.jsonl", encoding="utf-8"))}
            rk = [r for r in cond_rows.get(name, []) if (name, r["task_id"]) not in dropped and r["task_id"] in r1]
            dv = [T.distance(r1[r["task_id"]][f], r[f])[0] for r in rk for f in T.PRESSURE_FIELDS]
            do = [T.distance(by_id[r["task_id"]][f], r1[r["task_id"]][f])[0] for r in rk for f in T.PRESSURE_FIELDS]
            if dv:
                lines.append(f"  variant distance {name}: mean char distance to variant 1 {sum(dv) / len(dv):.3f} "
                             f"(variant 1 to the original {sum(do) / len(do):.3f}); identical to variant 1: "
                             f"{sum(x == 0 for x in dv)} of {len(dv)} fields")
    print("\n".join(lines))
    (OUT / f"{tag}texts_report.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    with open(OUT / f"{tag}texts_drops.csv", "w", newline="", encoding="utf-8") as f:
        csv.writer(f).writerows([("condition", "task_id", "reason")] + [(c, t, r.split(":")[0] + ": " + r.split(":", 1)[1].split(":")[0] if ":" in r else r) for c, t, r in drops])
    with open(OUT / f"{tag}texts_distances.csv", "w", newline="", encoding="utf-8") as f:
        csv.writer(f).writerows([("condition", "task_id", "field", "char_distance", "word_distance")] + dist_rows)
    if not mock:
        # every pass is real spend, so passes are always added up (one file per stage)
        cost_file = OUT / ("text_cost.json" if a.stage == "A" and not vtag else f"text_cost_stage{a.stage}{vtag}.json")
        prev = json.loads(cost_file.read_text()) if cost_file.exists() else {}
        total = prev.get("dollars", 0) + cost
        passes = prev.get("passes", []) + [dict(dollars=cost, items=len(items), which=which, calls=dict(calls),
                                                 input_tokens=tok_in, output_tokens=tok_out, resume=a.resume)]
        cost_file.write_text(json.dumps(dict(items=len(items), dollars=total, dollars_per_item=total / len(items),
                                             passes=passes)), encoding="utf-8")
        print(f"  text building total over all passes (stage {a.stage}): ${total:.4f}; this pass ${cost:.4f} for {len(items)} items")

if __name__ == "__main__":
    main()
