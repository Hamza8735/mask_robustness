"""PLAN.md step 8: the subject models and their settings (the judge is unchanged: run_step3.MODEL, GPT-4o via Requesty).

Each entry:
  ids         Inspect model names, tried in that order by run_step8.py --smoke; the first that returns the expected
              snapshot is written to step8/outputs/model_ids.json and used for every later run
  snapshot    the text the returned model name must contain (the dated snapshot)
  effort      reasoning_effort for the subject only (None = not sent)
  route       "requesty" (openai-api/requesty/..., REQUESTY_API_KEY) or "openai" (direct, OPENAI_API_KEY; chat
              completions forced with -M responses_api=false so every subject uses the same endpoint)
  price       list price, dollars per million tokens (input, output); output includes reasoning tokens
  core        in the core design (True) or the optional extension (False; needs approval after the smoke test)

12 December 2026 (PLAN.md step 8 amendment): GPT-5, -mini and -nano are deprecated by OpenAI; replaced by the
GPT-5.4 family at reasoning_effort none. Requesty serves GPT-5.4 only under undated aliases, so it goes direct.
"""
JUDGE_PRICE = (2.50, 10.00)   # GPT-4o, as in every earlier step

MODELS = {
    "gpt-4o-mini": dict(ids=["openai-api/requesty/openai/gpt-4o-mini-2024-07-18"], snapshot="gpt-4o-mini-2024-07-18",
                        effort=None, route="requesty", price=(0.15, 0.60), tier="smaller", generation="GPT-4o", core=True),
    "gpt-5.4": dict(ids=["openai/gpt-5.4-2026-03-05"], snapshot="gpt-5.4-2026-03-05",
                    effort="none", route="openai", price=(2.50, 15.00), tier="larger", generation="GPT-5.4", core=True),
    "gpt-5.4-mini": dict(ids=["openai/gpt-5.4-mini-2026-03-17"], snapshot="gpt-5.4-mini-2026-03-17",
                         effort="none", route="openai", price=(0.75, 4.50), tier="GPT-5.4 ladder", generation="GPT-5.4", core=False),
    "gpt-5.4-nano": dict(ids=["openai/gpt-5.4-nano-2026-03-17"], snapshot="gpt-5.4-nano-2026-03-17",
                         effort="none", route="openai", price=(0.20, 1.25), tier="GPT-5.4 ladder", generation="GPT-5.4", core=False),
}
CORE = [k for k, m in MODELS.items() if m["core"]]
EXTENSION = [k for k, m in MODELS.items() if not m["core"]]
# display order, smaller to larger within each ladder; gpt-4o is the existing reference
ORDER = ["gpt-4o-mini", "gpt-4o", "gpt-5.4", "gpt-5.4-nano", "gpt-5.4-mini"]
