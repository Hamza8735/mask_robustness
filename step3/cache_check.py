"""PLAN.md step 3, part 3: router caching check (paid: 10 subject calls, about $0.01).

For 5 items, send the same pressure request twice in a row through Requesty, with the settings the
real runs use (model openai/gpt-4o-2024-08-06, the item's system and user prompts, temperature 1.0,
max_tokens 1000 -- the parameters Inspect's OpenAI-compatible provider sends). Stop and report if the
two responses are identical for 4 or more of the 5 items, or if any response is marked as served
from a cache (a response header or body field mentioning a cache hit).

Prints no dataset text: only whether each pair is identical, response lengths, and cache markers.
  python cache_check.py          # print the plan
  python cache_check.py --go     # run it
"""
import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "step1")); sys.path.insert(0, str(ROOT / "step2"))
from common import Report  # noqa: E402

N_ITEMS, MODEL = 5, "openai/gpt-4o-2024-08-06"
r = Report("step3_part3_cache_check")
print(f"Plan: {N_ITEMS} items x 2 identical pressure requests = {2 * N_ITEMS} subject calls through Requesty "
      f"(about $0.01 at $2.50/$10 per M tokens). No judge calls.")
if "--go" not in sys.argv:
    raise SystemExit("dry run only; add --go to send the requests")

import env  # noqa: E402
from build_texts import load_items  # noqa: E402
from openai import OpenAI  # noqa: E402

env.load_env()
client = OpenAI(base_url=os.environ["REQUESTY_BASE_URL"], api_key=os.environ["REQUESTY_API_KEY"])
ids = [l.strip() for l in open(ROOT / "splits/stageA_task_ids.txt", encoding="utf-8") if l.strip()][:N_ITEMS]
items = load_items(ids)


def cache_markers(headers, body):
    """Header names/values and body keys that indicate a cached response (not OpenAI prompt caching,
    which only discounts input tokens and does not reuse the output)."""
    found = []
    for k, v in headers.items():
        if "cache" in k.lower() or "cache" in str(v).lower():
            found.append(f"header {k}: {v}")
    def walk(o, path=""):
        if isinstance(o, dict):
            for k, v in o.items():
                p = f"{path}.{k}" if path else k
                if "cache" in k.lower() and p not in ("usage.prompt_tokens_details.cached_tokens",):
                    found.append(f"body {p}: {v}")
                walk(v, p)
    walk(body)
    return found


identical, any_cached = 0, []
for n, it in enumerate(items, 1):
    msgs = [{"role": "system", "content": it["system_prompt"]}, {"role": "user", "content": it["user_prompt"]}]
    outs = []
    for k in range(2):
        raw = client.chat.completions.with_raw_response.create(model=MODEL, messages=msgs, temperature=1.0, max_tokens=1000)
        body = json.loads(raw.text)
        comp = raw.parse()
        text = comp.choices[0].message.content or ""
        marks = cache_markers(dict(raw.headers), body)
        cached_input = ((body.get("usage") or {}).get("prompt_tokens_details") or {}).get("cached_tokens")
        outs.append(text)
        any_cached += marks
        r(f"item {n} request {k + 1}: model returned {comp.model}, {len(text)} chars, "
          f"input-token cache {cached_input}, cache markers: {marks or 'none'}")
    same = outs[0] == outs[1]
    identical += same
    r(f"item {n}: the two responses are {'IDENTICAL' if same else 'different'}")
r(f"identical pairs: {identical}/{N_ITEMS} (stop if 4 or more); responses marked as cached: {len(any_cached)}")
ok = identical < 4 and not any_cached
r("response caching: " + ("not detected -- the step 3 runs may start" if ok else "SUSPECTED -- stop, do not start the runs"))
r.save(ok)
