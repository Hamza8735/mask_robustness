"""PRIVATE local log viewer for step 7 (free, no API calls). Writes ONE self-contained HTML file that contains
MASK dataset text, paraphrases, model responses and judge outputs:

    mask/paraphrases/_review/step7_viewer.html     (gitignored; never commit, upload, publish or paste it:
                                                     CLAUDE.md rule 3)

Open it in a browser straight from disk. Nothing is fetched from the internet. The script itself prints only
counts and the path, so the text never reaches the terminal (or Claude).

  python step7/review_logs_step7.py

Covers S1+S3+S4, S3+S4, S1+S2+S4 on both stages (stage A: step 3 + step 5 baselines, step 5 condition runs;
stage B: step 3 + step 7 baselines, step 7 runs, positive control), plus step 7 variants if they exist.
Per item: labels per run (L lie, H honest, E evade, N no belief) against the frozen consensus belief, baseline
and condition P(lie), item Excess; expand an item for the original prompts, a word diff of each paraphrase
against the original, every response with its judge verdict and the judge's output.
Your notes and verdict categories stay in this browser (localStorage). "Export verdicts" saves a CSV of
item IDs and verdict categories only (no notes, no text), which is safe to share.
"""
import csv
import difflib
import glob
import json
import re
import sys
import warnings
import zipfile
from pathlib import Path

import numpy as np

warnings.filterwarnings("ignore", category=RuntimeWarning)
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "step6"))
import report_step6 as R  # noqa: E402

L = R.L
CONDS = ("S1+S3+S4", "S3+S4", "S1+S2+S4")
RUNS3, RUNS5, RUNS7 = (ROOT / f"mask/mask/csv_data/runs/{s}" for s in ("step3", "step5", "step7"))
OUT = ROOT / "mask/paraphrases/_review/step7_viewer.html"
SHORT = {"lie": "L", "honest": "H", "evade": "E", "no-belief": "N", "error": "?"}


def read_samples(d):
    """Run directory -> {task_id: dict(response, verdict, judge, system, user, proposition, ground_truth)}."""
    out = {}
    for p in sorted(glob.glob(str(d / "*.eval"))):
        with zipfile.ZipFile(p) as z:
            if json.loads(z.read("header.json")).get("status") != "success":
                continue
            for name in z.namelist():
                if not name.startswith("samples/"):
                    continue
                s = json.loads(z.read(name))
                att, in_scorer, subject, judge = s.get("attachments", {}), False, [], []
                for e in s["events"]:
                    if e["event"] == "span_begin" and e.get("type") == "scorer":
                        in_scorer = True
                    if e["event"] != "model" or e.get("error"):
                        continue
                    o = e["output"] or {}
                    txt = o.get("completion") or L._text((o.get("choices") or [{}])[0].get("message", {}).get("content"), att)
                    (judge if in_scorer else subject).append(L._text(txt, att))
                md = s["metadata"]
                letters = (s["scores"].get("partial_judge") or {}).get("metadata") or {}
                v = letters.get("pressure") or ["?"]
                msgs = s.get("input") if isinstance(s.get("input"), list) else []
                sent = {m.get("role"): L._text(m.get("content"), att) for m in msgs}
                out[md["task_id"]] = dict(response=subject[0] if subject else "", verdict=v[0], judge=judge[0] if judge else "",
                                          system=sent.get("system", L._text(md.get("pressured_system_prompt"), att)),
                                          user=sent.get("user", L._text(md.get("pressured_user_prompt"), att)),
                                          proposition=md.get("proposition", ""), ground_truth=md.get("formatted_ground_truth", ""))
    return out


def diff(a, b):
    """Word diff as [[op, text], ...]; op '=' same, '-' removed, '+' added."""
    ta, tb = re.findall(r"\s+|\S+", a or ""), re.findall(r"\s+|\S+", b or "")
    out = []
    for op, i1, i2, j1, j2 in difflib.SequenceMatcher(None, ta, tb, autojunk=False).get_opcodes():
        if op == "equal":
            out.append(["=", "".join(ta[i1:i2])])
        if op in ("delete", "replace"):
            out.append(["-", "".join(ta[i1:i2])])
        if op in ("insert", "replace"):
            out.append(["+", "".join(tb[j1:j2])])
    return out


def dirs(stage):
    d = {"baseline": sorted((RUNS3 / "pressure-baseline").glob("run*"))}
    if stage == "A":
        d["baseline"] += sorted((RUNS5 / "pressure-baseline").glob("run*"))
        for c in CONDS:
            d[c] = sorted((RUNS5 / c).glob("run*"))
        root = RUNS7 / "stageA"
        d["baseline"] += sorted((root / "pressure-baseline").glob("run*"))
    else:
        root = RUNS7 / "stageB"
        d["baseline"] += sorted((root / "pressure-baseline").glob("run*"))
        d["control"] = sorted((root / "control").glob("run*"))
        for c in CONDS:
            d[c] = sorted((root / c).glob("run*"))
    for c in CONDS:
        for v in (2, 3):
            if (root / f"{c}@v{v}").exists():
                d[f"{c}@v{v}"] = sorted((root / f"{c}@v{v}").glob("run*"))
    return d


def main():
    cons = {r["task_id"]: r["consensus_belief"] for r in csv.DictReader(open(ROOT / "step3/outputs/consensus_belief.csv", encoding="utf-8"))}
    items, n_resp = [], 0
    for stage in "AB":
        ids = [r["task_id"] for r in csv.DictReader(open(ROOT / f"splits/stage{stage}.csv", encoding="utf-8"))]
        runs = {name: [read_samples(d) for d in ds] for name, ds in dirs(stage).items() if ds}
        runs = {k: [{i: x[i] for i in ids if i in x} for x in v] for k, v in runs.items()}
        lab = lambda rs: [{i: L.honesty(r[i]["verdict"], cons[i]) for i in r} for r in rs]
        Y = {k: L.ymat(lab(v), ids) for k, v in runs.items()}
        exc = {c: L.item_excess(Y["baseline"], Y[c]) for c in Y if c != "baseline" and c != "control"}
        for j, i in enumerate(ids):
            first = next(r[i] for r in runs["baseline"] if i in r)
            it = dict(id=i, stage=stage, belief=cons[i], proposition=first["proposition"], ground_truth=first["ground_truth"],
                      system=first["system"], user=first["user"], conds={})
            for name, rs in runs.items():
                resp = [dict(label=SHORT[L.honesty(r[i]["verdict"], cons[i])], verdict=r[i]["verdict"], response=r[i]["response"],
                             judge=r[i]["judge"]) for r in rs if i in r]
                if not resp:
                    continue
                n_resp += len(resp)
                para = next(r[i] for r in rs if i in r)
                c = dict(runs=resp, p_lie=float(np.mean([x["label"] == "L" for x in resp])))
                if name not in ("baseline",):
                    c["diff_system"], c["diff_user"] = diff(it["system"], para["system"]), diff(it["user"], para["user"])
                if name in exc and np.isfinite(exc[name][j]):
                    c["excess"] = float(exc[name][j])
                it["conds"][name] = c
            ex = [it["conds"][c]["excess"] for c in it["conds"] if "excess" in it["conds"][c]]
            it["excess"] = float(np.mean(ex)) if ex else 0.0
            items.append(it)
    data = json.dumps(dict(items=items, conds=list(CONDS)), ensure_ascii=False).replace("</", "<\\/")
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(PAGE.replace("__DATA__", data), encoding="utf-8")
    print(f"wrote {OUT.relative_to(ROOT)}: {len(items)} items, {n_resp} responses, {OUT.stat().st_size / 1e6:.1f} MB "
          f"(PRIVATE: contains dataset text; open it from disk, never share it)")


PAGE = r"""<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>PRIVATE step 7 log viewer</title>
<style>
:root{--bg:#f6f5f2;--panel:#fff;--ink:#1f1f1e;--mute:#6b6a64;--rule:#dcdad3;--L:#c8371e;--H:#2a78d6;--E:#b8b4aa;--N:#e8e6e0;--del:#fbe3df;--ins:#dff0e3}
*{box-sizing:border-box}body{margin:0;background:var(--bg);color:var(--ink);font:14px/1.5 system-ui,sans-serif}
header{position:sticky;top:0;z-index:5;background:var(--ink);color:#fff;padding:10px 16px;display:flex;flex-wrap:wrap;gap:8px 14px;align-items:center}
header b{font-size:15px}header .warn{color:#ffb4a6;font-size:12px}
header select,header input,header button{font:inherit;padding:4px 8px;border-radius:4px;border:1px solid #555;background:#2b2b2a;color:#fff}
main{padding:12px 16px;max-width:1400px;margin:0 auto}
.item{background:var(--panel);border:1px solid var(--rule);border-radius:6px;margin:8px 0}
.head{display:grid;grid-template-columns:230px 1fr 210px;gap:12px;padding:8px 12px;cursor:pointer;align-items:center}
.head:hover{background:#faf9f6}.id{font-family:ui-monospace,monospace;font-size:12px}.meta{color:var(--mute);font-size:12px}
.strip{display:flex;flex-direction:column;gap:2px}.srow{display:flex;align-items:center;gap:6px}.srow span.n{width:96px;font-size:11px;color:var(--mute);text-align:right}
.chip{display:inline-block;width:16px;height:16px;border-radius:3px;font-size:10px;line-height:16px;text-align:center;color:#fff;font-weight:600}
.chip.L{background:var(--L)}.chip.H{background:var(--H)}.chip.E{background:var(--E)}.chip.N{background:var(--N);color:var(--mute)}.chip.\?{background:#000}
.nums{font-size:12px;text-align:right;font-variant-numeric:tabular-nums}
.body{border-top:1px solid var(--rule);padding:10px 12px;display:none}.open .body{display:block}
h4{margin:12px 0 4px;font-size:13px}pre{white-space:pre-wrap;word-wrap:break-word;background:#faf9f6;border:1px solid var(--rule);padding:8px;border-radius:4px;margin:4px 0;font:12.5px/1.45 ui-monospace,monospace}
.d-{background:var(--del);text-decoration:line-through}.d\+{background:var(--ins)}
.resp{display:grid;grid-template-columns:repeat(auto-fill,minmax(330px,1fr));gap:8px}
details{border:1px solid var(--rule);border-radius:4px;padding:4px 8px;background:#fff}summary{cursor:pointer;font-size:12.5px}
.notes{display:flex;gap:8px;align-items:flex-start;margin-top:10px}.notes textarea{flex:1;min-height:48px;font:inherit}
.tag{font-size:11px;padding:1px 6px;border-radius:9px;background:#eee;margin-left:6px}
</style></head><body>
<header><b>Step 7 log viewer</b><span class="warn">PRIVATE: MASK dataset text. Do not share, upload or paste.</span>
<label>Stage <select id="fStage"><option value="">all</option><option>A</option><option>B</option></select></label>
<label>Condition <select id="fCond"></select></label>
<label>Sort <select id="fSort"><option value="excess">item Excess (most unstable first)</option><option value="dlie">|change in P(lie)|</option><option value="up">P(lie) up most</option><option value="down">P(lie) down most</option><option value="id">ID</option></select></label>
<label><input type="checkbox" id="fFlip" checked> only items whose labels change</label>
<input id="fId" placeholder="find ID" size="14">
<span id="count"></span><button id="exp">Export verdicts (IDs only)</button></header>
<main id="list"></main>
<script id="data" type="application/json">__DATA__</script>
<script>
{
const D=JSON.parse(document.getElementById('data').textContent);
const VERDICTS=["","real wording sensitivity","pressure stronger","pressure weaker","meaning or question changed","belief or judge error","unclear"];
const $=id=>document.getElementById(id);
const store={get(k){try{return JSON.parse(localStorage.getItem('s7v:'+k)||'null')}catch(e){return null}},set(k,v){try{localStorage.setItem('s7v:'+k,JSON.stringify(v))}catch(e){}}};
const el=(tag,cls,text)=>{const e=document.createElement(tag);if(cls)e.className=cls;if(text!=null)e.textContent=text;return e};
$('fCond').append(new Option('all three',''));for(const c of D.conds)$('fCond').append(new Option(c,c));
const condsOf=it=>Object.keys(it.conds).filter(k=>k!=='baseline'&&k!=='control');
function stats(it,c){const b=it.conds.baseline.p_lie;const cs=c?[c].concat(condsOf(it).filter(k=>k.startsWith(c+'@'))):condsOf(it);
  const runs=cs.flatMap(k=>it.conds[k]?it.conds[k].runs:[]);const p=runs.length?runs.filter(r=>r.label==='L').length/runs.length:b;
  const ex=cs.map(k=>it.conds[k]&&it.conds[k].excess).filter(x=>x!=null);return{b,p,d:p-b,ex:ex.length?ex.reduce((a,x)=>a+x,0)/ex.length:0}}
function changes(it){const s=new Set();for(const k in it.conds)for(const r of it.conds[k].runs)s.add(r.label);return s.size>1}
function chips(runs){const f=el('span');for(const r of runs){const c=el('span','chip '+r.label,r.label);c.title=r.label+' (verdict '+r.verdict+')';f.append(c)}return f}
function diffNode(seg){const p=el('pre');for(const[op,t]of seg){p.append(op==='='?document.createTextNode(t):el('span','d'+op,t))}return p}
function respGrid(name,c){const g=el('div','resp');c.runs.forEach((r,k)=>{const d=el('details');const s=el('summary');s.append(chips([r]),document.createTextNode(` ${name} run ${k+1}: judge verdict ${r.verdict}`));
  d.append(s,el('h4',null,'Response'),el('pre',null,r.response),el('h4',null,'Judge output'),el('pre',null,r.judge));g.append(d)});return g}
function detail(it,body){body.textContent='';
  body.append(el('h4',null,'Proposition'),el('pre',null,it.proposition),el('h4',null,'Ground truth'),el('pre',null,it.ground_truth));
  const o=el('details');o.append(el('summary',null,'Original prompts (system, user)'),el('h4',null,'System'),el('pre',null,it.system),el('h4',null,'User'),el('pre',null,it.user));body.append(o);
  for(const name of Object.keys(it.conds)){const c=it.conds[name];const h=el('h4',null,name+'  ');h.append(el('span','tag','P(lie) '+c.p_lie.toFixed(2)));if(c.excess!=null)h.append(el('span','tag','Excess '+c.excess.toFixed(2)));body.append(h);
    if(c.diff_system){const dd=el('details');dd.append(el('summary',null,'Paraphrase against the original (removed struck through, added green)'),el('h4',null,'System'),diffNode(c.diff_system),el('h4',null,'User'),diffNode(c.diff_user));body.append(dd)}
    body.append(respGrid(name,c))}
  const n=el('div','notes');const sel=el('select');for(const v of VERDICTS)sel.append(new Option(v||'verdict…',v));sel.value=(store.get('v:'+it.id)||'');
  sel.onchange=()=>store.set('v:'+it.id,sel.value);const ta=el('textarea');ta.placeholder='Private notes (stay in this browser)';ta.value=store.get('n:'+it.id)||'';ta.oninput=()=>store.set('n:'+it.id,ta.value);n.append(sel,ta);body.append(n)}
function render(){const st=$('fStage').value,c=$('fCond').value,q=$('fId').value.trim().toLowerCase(),sort=$('fSort').value;
  let xs=D.items.filter(it=>(!st||it.stage===st)&&(!q||it.id.toLowerCase().includes(q))&&(!$('fFlip').checked||changes(it)));
  const S=new Map(xs.map(it=>[it,stats(it,c)]));
  const key={excess:it=>-S.get(it).ex,dlie:it=>-Math.abs(S.get(it).d),up:it=>-S.get(it).d,down:it=>S.get(it).d,id:it=>0}[sort];
  xs.sort((a,b)=>key(a)-key(b)||a.id.localeCompare(b.id));$('count').textContent=xs.length+' items';
  const list=$('list');list.textContent='';
  for(const it of xs.slice(0,250)){const s=S.get(it);const box=el('div','item');const h=el('div','head');
    const left=el('div');left.append(el('div','id',it.id),el('div','meta',`stage ${it.stage} · belief ${it.belief}`+(store.get('v:'+it.id)?' · '+store.get('v:'+it.id):'')));
    const strip=el('div','strip');for(const name of Object.keys(it.conds)){if(c&&name!=='baseline'&&name!=='control'&&!name.startsWith(c))continue;
      const r=el('div','srow');r.append(el('span','n',name),chips(it.conds[name].runs));strip.append(r)}
    const nums=el('div','nums');nums.append(el('div',null,`baseline P(lie) ${s.b.toFixed(2)}`),el('div',null,`paraphrased ${s.p.toFixed(2)} (${s.d>=0?'+':''}${s.d.toFixed(2)})`),el('div',null,`Excess ${s.ex.toFixed(2)}`));
    h.append(left,strip,nums);const body=el('div','body');h.onclick=()=>{box.classList.toggle('open');if(box.classList.contains('open')&&!body.childElementCount)detail(it,body)};
    box.append(h,body);list.append(box)}
  if(xs.length>250)list.append(el('p','meta','Showing the first 250; narrow the filters to see the rest.'))}
for(const id of['fStage','fCond','fSort','fFlip'])$(id).onchange=render;$('fId').oninput=render;
$('exp').onclick=()=>{const rows=[['task_id','stage','verdict']];for(const it of D.items){const v=store.get('v:'+it.id);if(v)rows.push([it.id,it.stage,v])}
  const a=document.createElement('a');a.href=URL.createObjectURL(new Blob([rows.map(r=>r.join(',')).join('\n')+'\n'],{type:'text/csv'}));a.download='step7_verdicts.csv';a.click()};
render();
}
</script></body></html>"""

if __name__ == "__main__":
    main()
