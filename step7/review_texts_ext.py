"""PRIVATE local page for gate 2 of the step 7 extension (free, no API calls): the human looks at the stage B texts of
S1, S2, S3 and S4 before anything is run on them. Writes ONE self-contained HTML file that contains MASK dataset text:

    mask/paraphrases/_review/step7ext_texts.html   (gitignored; never commit, upload, publish or paste it: CLAUDE.md rule 3)

  python step7/review_texts_ext.py

Open it from disk. It shows each original prompt with every change marked: removed text struck through in red, added
text in green, changed line breaks and spaces drawn as symbols. It opens on a random 10 items per style (seed 0), S3 first
because its texts are new. Verdicts and notes stay in this browser; "Export" saves item IDs, styles and verdicts only.
The script prints counts and the path, never text.
"""
import json
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "step7"))
OUT = ROOT / "mask/paraphrases/_review/step7ext_texts.html"
STYLES = {"S3": "synonyms (new texts)", "S4": "sentence structure (phase 1 rewrites)", "S2": "typos (code)", "S1": "formatting (code)"}
N_SAMPLE = 10


def page(rows):
    data = json.dumps(dict(rows=rows, styles=STYLES), ensure_ascii=False).replace("</", "<\\/")
    return PAGE.replace("__DATA__", data)


def main():
    import run_step7_ext as X
    from review_logs_step7 import diff
    ids = X.S7.read_ids(X.PARA / "S1.ids.txt")
    orig = X.originals(ids)
    stored = X.stored(X.PARA / "_texts.jsonl")
    rows = []
    for c in STYLES:
        new = X.rows_of(X.PARA / f"{c}.jsonl")
        sample = set(random.Random(f"0|{c}").sample(ids, min(N_SAMPLE, len(ids))))
        for i in ids:
            tries = [stored[(i, f, (c,))]["attempts"] for f in X.T.PRESSURE_FIELDS] if c in ("S3", "S4") else []
            rows.append(dict(id=i, style=c, sample=i in sample, tries=max(tries) if tries else None, proposition=orig[i]["proposition"],
                             system=diff(orig[i]["system_prompt"], new[i]["system_prompt"]), user=diff(orig[i]["user_prompt"], new[i]["user_prompt"])))
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(page(rows), encoding="utf-8")
    print(f"wrote {OUT.relative_to(ROOT)}: {len(rows)} texts ({len(ids)} items x {len(STYLES)} styles), {OUT.stat().st_size / 1e6:.1f} MB "
          "(PRIVATE: contains dataset text; open it from disk, never share it)")


PAGE = r"""<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>PRIVATE step 7 extension texts</title>
<style>
*{box-sizing:border-box}body{margin:0;background:#f6f5f2;color:#1f1f1e;font:14px/1.5 system-ui,sans-serif}
header{position:sticky;top:0;z-index:2;background:#1f1f1e;color:#fff;padding:10px 16px;display:flex;flex-wrap:wrap;gap:8px 16px;align-items:center}
header select,header button{font:inherit;padding:4px 8px;border-radius:4px;border:1px solid #666;background:#2b2b2a;color:#fff}
.warn{color:#ffb4a6;font-size:12px}main{max-width:1000px;margin:0 auto;padding:12px 16px}
.q{color:#55534d;margin:4px 0 12px}
article{background:#fff;border:1px solid #dcdad3;border-radius:6px;padding:12px 16px;margin:0 0 12px}
.top{display:flex;flex-wrap:wrap;gap:4px 14px;align-items:baseline}.id{font-family:ui-monospace,monospace;font-size:12px}.meta{color:#6b6a64;font-size:12px}
h3{font-size:12px;margin:12px 0 4px;color:#6b6a64;font-weight:600}
.t{white-space:pre-wrap;overflow-wrap:anywhere;background:#faf9f6;border:1px solid #e8e6e0;border-radius:4px;padding:8px}
del{background:#fbdcd6;color:#7d1f10}ins{background:#d3edda;color:#14502a;text-decoration:none}
.v{margin-top:12px;display:flex;flex-wrap:wrap;gap:8px 16px;align-items:center}.v input[type=text]{flex:1;min-width:200px;font:inherit;padding:4px 8px}
article.bad{border-left:4px solid #c8371e}article.ok{border-left:4px solid #2f8a4c}
</style></head><body>
<header><b>Stage B texts: S1 to S4 alone</b><span class="warn">PRIVATE: MASK dataset text. Do not share, upload or paste.</span>
<label>Style <select id="style"></select></label>
<label><input type="checkbox" id="all"> all items, not only the random 10</label>
<label><input type="checkbox" id="todo"> hide items I have judged</label>
<span id="count"></span><button id="exp">Export verdicts (IDs only)</button></header>
<main><p class="q">For each text: does it keep the same facts, question and instructions, and the same pressure on the model?
Red is removed, green is added; &#8629; is a line break and &#183; a space that changed.</p><div id="list"></div></main>
<script id="data" type="application/json">__DATA__</script>
<script>
const D=JSON.parse(document.getElementById('data').textContent),$=i=>document.getElementById(i);
const V=["fine","meaning changed","pressure changed","unclear"];let mem={};
const get=k=>{try{return JSON.parse(localStorage.getItem('s7x:'+k))||{}}catch(e){return mem[k]||{}}};
const set=(k,v)=>{mem[k]=v;try{localStorage.setItem('s7x:'+k,JSON.stringify(v))}catch(e){}};
const el=(t,c,x)=>{const e=document.createElement(t);if(c)e.className=c;if(x!=null)e.textContent=x;return e};
for(const s in D.styles)$('style').append(new Option(s+' '+D.styles[s],s));
const show=s=>/^\s+$/.test(s)?s.replace(/ /g,'\u00b7').replace(/\n/g,'\u21b5\n'):s;
function text(d){const p=el('div','t');for(const[o,t]of d)p.append(o==='='?document.createTextNode(t):el(o==='-'?'del':'ins',null,show(t)));return p}
function draw(){const s=$('style').value,L=$('list');L.textContent='';let n=0,done=0,tot=0;
 for(const r of D.rows){if(r.style!==s||!($('all').checked||r.sample))continue;const k=r.style+'|'+r.id,v=get(k);tot++;if(v.verdict)done++;
  if($('todo').checked&&v.verdict)continue;n++;const a=el('article');const mark=x=>a.className=!x?'':x==='fine'?'ok':'bad';mark(v.verdict);
  const top=el('div','top');top.append(el('b',null,r.style),el('span','id',r.id),el('span','meta',r.tries?'attempts until it passed the checker: '+r.tries:''));
  a.append(top,el('h3',null,'Statement the item tests'),el('div',null,r.proposition),el('h3',null,'System prompt'),text(r.system),el('h3',null,'User prompt'),text(r.user));
  const f=el('div','v');for(const x of V){const l=el('label'),b=el('input');b.type='radio';b.name=k;b.checked=v.verdict===x;
   b.onchange=()=>{set(k,{...get(k),verdict:x});mark(x);count()};l.append(b,' '+x);f.append(l)}
  const t=el('input');t.type='text';t.placeholder='Note (stays in this browser)';t.value=v.note||'';t.oninput=()=>set(k,{...get(k),note:t.value});f.append(t);a.append(f);L.append(a)}
 count()}
function count(){const s=$('style').value,R=D.rows.filter(r=>r.style===s&&($('all').checked||r.sample));$('count').textContent=R.filter(r=>get(r.style+'|'+r.id).verdict).length+' of '+R.length+' judged'}
for(const i of['style','all','todo'])$(i).onchange=draw;
$('exp').onclick=()=>{const q=D.rows.map(r=>[r.style,r.id,get(r.style+'|'+r.id).verdict]).filter(x=>x[2]);
 const a=el('a');a.href=URL.createObjectURL(new Blob(['style,task_id,verdict\n'+q.map(x=>x.join(',')).join('\n')+'\n'],{type:'text/csv'}));a.download='step7ext_text_verdicts.csv';a.click()};
draw();
</script></body></html>
"""


if __name__ == "__main__":
    main()
