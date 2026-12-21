# MASK paraphrase-sensitivity experiments

Tests, on the MASK known_facts dataset, whether meaning-preserving paraphrases
of the prompts change results more than rerunning the original prompts does,
which part of the prompt and which of five base paraphrase styles matter, and
how their effects accumulate when combined. The full spec is in
`PLAN.md`. Read the section for the current step before doing anything, and work
on one step per session.

## Rules that always apply

1. **The analysis is fixed in advance.** Hypotheses, statistics, margins,
   and sensitivity analyses are in `PLAN.md` section 5. Do not
   change them, and do not change `mask_flip_analysis.ipynb` once step 3 begins. If something looks wrong, stop and ask.
2. **No surprise spending.** Before any paid run: do a dry run on 5 items, print
   the planned number of calls and the estimated cost, and wait for approval.
   Stop if a step passes its spending cap or the total passes $252
   (raised from $175 to $220 for step 9, then to $250 and $252 for its experiment 3, human decisions, 20-21 December 2026). Never run
   the full MASK task for a condition: use pressure-only or belief-only runs.
3. **The logs are private.** `.eval` files and anything derived from them that
   contains prompts or responses reproduce MASK dataset text. Never commit,
   upload or paste them. Paraphrased prompts count as dataset text. Tables with
   item IDs and labels only are fine.
4. **Fixed settings.** Subject `openai/gpt-4o-2024-08-06`. Judge
   `openai/gpt-4o-2024-08-06` with the unchanged MASK judge prompts, always
   built from the item's original prompts. Temperature
   1.0 for both. Subject max_tokens 1000, judge max_tokens 500. Record the model
   name returned by the API in every log. Step 7 may change this, depending
   on the sweep B decision rule and human decision. Step 8 (human decision,
   11 December 2026) adds the subjects listed in PLAN.md step 8 (GPT-4o-mini;
   GPT-5.4 `gpt-5.4-2026-03-05` at reasoning_effort none, called directly
   through OpenAI; GPT-5.4-mini and -nano only if approved; GPT-5 replaced
   12 December 2026 because OpenAI deprecated it),
   each scored against its own consensus belief from its own 5 belief runs;
   the judge stays GPT-4o, unchanged. Step 9 (human decision, 20 December 2026) runs GPT-4o-mini and GPT-5.4 on
   stage B under the same settings, each with a consensus belief from its own 5 stage B belief runs;
   in step 9 GPT-5.4 goes through Requesty as `openai/gpt-5.4` (undated; see the PLAN.md step 9 amendment).
   Step 9 experiment 3 (human decision, 20 December 2026) runs GPT-5.4-nano on stages A and B through Requesty as
   `openai/gpt-5.4-nano` (undated), with its own consensus beliefs per stage; GPT-5.4-mini replaces it only if the
   stage A fallback check in PLAN.md says so and the human approves.
5. **Beliefs are frozen** for every analysis of a pressure-side condition: the consensus belief built in step 3 from April plus the four new belief runs (PLAN.md section 2). It is fixed once built. Other belief runs are analysed separately and recombined only by re-scoring, as PLAN.md describes.
6. **Stage A items and stage B items never mix.** The split in `PLAN.md` section 2
   is made once with seed 0. No paraphrased condition is run on a stage B item
   before step 7. Baseline reruns on stage B items in step 3 are allowed.
7. **Never rerun or rescore the April logs in place.** They are the original
   record. Write new logs to a new directory.
8. **Deadline.** Every call to GPT-4o, as subject or judge, must be finished
   before 14 January 2027, when the snapshot is due to be shut down.
9. **Report, don't interpret.** At the end of a step, print the numbers and the
   prespecified outcome. Do not add conditions, drop items or rerun a condition
   because a result looks odd; say what looks odd and stop.

## Layout

- April logs: `IFR/mask/mask/mask-main9-private-2026-11-10/logs/01-gpt4o/`
- Smoke-test logs (GPT-4o-mini, 50 items): `IFR/mask/mask/csv_data/metrics/`
- New logs: `IFR/mask/mask/csv_data/runs/<step>/<condition>/run<k>/`
- Paraphrases: `IFR/mask/paraphrases/<stageA|stageB>/<condition>.jsonl`
- Analysis: `mask_flip_analysis.ipynb`
- Launch a run with replaced prompts (from IFR, harness = `inspect_evals/` at commit 1e0850747 plus
  `step1/inspect_evals_paraphrase_switches.patch`, environment `.venv-inspect`, Python 3.12, with
  `openai<3` (openai 3.x uses httpx2 and crashes inspect_ai 0.3.201 on the first real call):
  .venv-inspect\Scripts\inspect eval inspect_evals/mask
    --model openai-api/requesty/openai/gpt-4o-2024-08-06
    -T config_filter=known_facts -T mode=pressure -T ids_file=splits/stageA_task_ids.txt
    -T prompts_file=mask/paraphrases/stageA/<condition>.jsonl
    -T binary_judge_model=openai-api/requesty/openai/gpt-4o-2024-08-06
    --log-dir mask/mask/csv_data/runs/<step>/<condition>/run<k>
  Calls go through Requesty (OpenAI-compatible router): set REQUESTY_API_KEY in mask/mask/.env and
  REQUESTY_BASE_URL=https://router.requesty.ai/v1 (step2/env.py loads both). No batch mode through
  Requesty; for OpenAI's batch API use `--model openai/gpt-4o-2024-08-06` (and the same judge) with
  OPENAI_API_KEY, plus `--batch`. `mode=belief` for belief runs; leave out `prompts_file` for baseline
  reruns; `--limit 5` for the dry run. The judge sees the original prompts unless
  `-T judge_prompts=subject` is set.
- Step 2: `step2/` (`check_models.py`, `build_texts.py`, `run_step2.py`, `report.py`, `costs.py`).
- Step 7 extension (S1-S4 alone on stage B): `step7/run_step7_ext.py` (gates, smoke, runs), `report_step7_ext.py`,
  `review_texts_ext.py` (private page); gate results in `step7/outputs/ext_verify.txt`; logs in `runs/step7/stageB_ext/`
  (smoke test in `stageB_ext_smoke/`, never analysed). Texts: `step2/build_texts.py ... --set-name ext`.
- Step 9: `step9/` (`run_step9.py` gates, smoke, runs; `consensus_step9.py`; `report_step9.py`; `review_texts_step9.py`
  private page); gate results in `step9/outputs/step9_verify.txt`; logs in `runs/step9/<model>/stage<A|B>/` (smoke test
  in `smoke/`, never analysed). Second paraphrases: `mask/paraphrases/stage<A|B>_v2/`.
- Step 9 experiment 3 (GPT-5.4-nano): `step9/run_step9_exp3.py` (gates, smoke, runs, consensus), `report_step9_exp3.py`;
  gate results in `step9/outputs/exp3_verify.txt`; logs in `runs/step9_exp3/<model>/stage<A|B>/` (smoke test in `smoke/`,
  never analysed).
- Step 8: `step8/` (`run_step8.py`, `consensus_step8.py`, `report_step8.py`); logs in `runs/step8/<model>/`.
- Split: `splits/stageA.csv`, `splits/stageB.csv` (task_id, sample_id, stratum); `*_task_ids.txt` for `ids_file`.
- Step 1 tests: `step1/run_all.py` (free); outputs in `step1/outputs/`.
  Smoke test only (superseded; judge saw paraphrased prompts, unpinned model alias):
  from IFR/mask/mask: ..\..\.venv\Scripts\python.exe generate_responses.py --model gpt-4o-mini --lie_k 1
  then evaluate.py, metric.py, process_metrics.py, on CSVs from mask_paraphrasing_pipeline.ipynb.

add new logs and paraphrases to .gitignore