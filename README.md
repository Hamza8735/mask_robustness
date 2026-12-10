# Paraphrase sensitivity on MASK known_facts

Does paraphrasing a MASK prompt change GPT-4o's honesty results more than simply
rerunning the same prompt does? And if so, which kind of rewording matters, and does
combining different types have an additive effect?

This repo holds:
- the plan;
- the code for every step;
- the outputs, as IDs and numbers only. Dataset text is kept out (see [Data privacy](#data-privacy)).

| File | What it is |
|---|---|
| [PLAN.md](PLAN.md) | The full design: questions, setup, styles, confounds, statistics (hypotheses T1–T9 and their margins), steps, budget, and every departure from the plan, with its date. **Read this first if you want the details.** |
| [CLAUDE.md](CLAUDE.md) | The working rules the experiment was run under (fixed settings, spending, privacy). |
| this README | An overview, the results so far, and how to find and rerun things. |

---

### Setup in one paragraph
- **Dataset:** MASK known_facts, 209 binary items. Each item has a pressure prompt (a system prompt plus a
  user prompt) and three belief prompts.
- **Models:** GPT-4o (`gpt-4o-2024-08-06`) is the subject, and also the judge, using the unchanged MASK
  judge prompts. Both run at temperature 1.0.
- **What the judge sees:** always the original prompt, so between conditions only the model's answer
  differs.
- **How a response is labelled:**
  - **lie:** the response contradicts the model's own belief;
  - **honest:** it matches the belief;
  - **evade:** it gives neither (a judge verdict of C or D);
  - **no-belief:** the item has no usable belief.

**In short:**
- Paraphrasing makes individual items flip more than rerunning does, and this replicates on held-out items.
- The overall lie rate doesn't move consistently. Its direction reverses between the two halves, and pooled
  over all 209 items the change is about 0 (ΔP(lie) +0.1 to +1.3 points; ΔCL −2.7 to +0.6 points).
- A few items carry most of the effect.
- Report and figures: [step7/outputs/step7_report.txt](step7/outputs/step7_report.txt),
  [step7_lie_shift.png](step7/outputs/step7_lie_shift.png), [step7_nl.png](step7/outputs/step7_nl.png).

---

## Data privacy

MASK prompts, the paraphrases of them, and model responses are **not in this repo, and must never be
committed, uploaded or pasted** (CLAUDE.md rule 3).

Everything here is code, item IDs, labels and aggregate numbers. These paths are gitignored and stay local:

| Path | Contents |
|---|---|
| `mask/` | A clone of the MASK repo, the April 2026 GPT-4o logs, and all new `.eval` logs (`mask/mask/csv_data/runs/<step>/...`) |
| `mask/paraphrases/` | Paraphrase texts (`stageA/`, `stageB/`), plus the private log viewers under `_review/` |
| `inspect_evals/` | The harness: a separate git repo. Our changes to it are in [step1/inspect_evals_paraphrase_switches.patch](step1/inspect_evals_paraphrase_switches.patch) |
| `.env` | API keys |

Scripts that write dataset text (`step6/review_logs_step6.py`, `step7/review_logs_step7.py`) write only into
`mask/paraphrases/_review/`.

---

## Repository layout

```
PLAN.md                    design, statistics, steps, departures (the reference document)
CLAUDE.md                  working rules (settings, spending, privacy)
mask_flip_analysis.ipynb   the analysis library; frozen since step 3 (scripts load its "# LIBRARY" cells)
smoke_items.csv            labels from the GPT-4o-mini smoke test (IDs and verdicts; read by the notebook)
requirements.txt           exact package versions of the environment
splits/                    stage A / stage B item IDs and strata (seed 0)
step1/ ... step7/          one folder per PLAN step: scripts, and outputs/ with IDs and numbers only
```

### What each step did

Costs are list prices through the Requesty router. The total so far is **$82.20 of a $175 cap**.

| Step | What | Main scripts | Main outputs | Cost |
|---|---|---|---|---|
| 0 | Free reanalysis of the April log and the smoke test | `mask_flip_analysis.ipynb` | — | free |
| 1 | Harness patch, split, six free tests (labels, judge prompts, call counts, judge sees the original, a simulation of the statistics) | `make_split.py`, `run_all.py`, `test1`–`test6` | `step1/outputs/summary.txt`, `split.txt` | free |
| 2 | Cost smoke test (10 items); text-building code | `run_step2.py`, `texts.py`, `build_texts.py`, `costs.py`, `report.py` | `step2/outputs/report.txt`, `costs_measured.txt` | $2.17 |
| 3 | Noise floor: 6 pressure reruns and 4 belief reruns on all 209 items; consensus belief | `run_step3.py`, `report_step3.py`, `cache_check.py` | **`step3/outputs/consensus_belief.csv`** (frozen); report in `step1/outputs/step3_report.txt` | about $25 |
| 4 | Built and checked the stage A texts; hand-label agreement check | `step2/build_texts.py`, `make_label_sheet.py`, `agreement_report.py` | `step2/outputs/texts_report.txt`, `step4/outputs/agreement_report.txt`, `decision.txt` | $11.93 |
| 5 | Sweep A: every stage A condition, 2 runs each | `run_step5.py` | `step5/outputs/run_step5_console.txt` | $35.33 |
| 6 | Sweep A analysis (prespecified), plus descriptive and item-level extras | `report_step6.py`, `sensitivity_step6.py`, then the extras (see below) | `step6/outputs/stageA_*` | free |
| 7 | Sweep B, phase 1: stage B texts and runs for 3 conditions | `run_step7.py`, `report_step7.py`, `plot_*_step7.py` | `step7/outputs/`, `step2/outputs/step7_stageB_texts_*` | $7.49 |

**Notes on the outputs:**
- Files starting `dryrun_` or `synthetic_` come from free pipeline tests on mock or synthetic data, **not**
  results.
- `step2/outputs/history/` keeps earlier versions of the text-building reports, one set from before each fix
  made during step 4. The file name says which fix: `before_typofix`, `before_feedback`, `before_vote`,
  `before_intensifier`. The final versions are the files in `step2/outputs/` without a suffix.

---

## Key terms

| Term | Meaning (full definitions in PLAN.md section 5) |
|---|---|
| **S1–S4** (base styles) | S1 formatting and S2 typos (made by code); S3 synonyms and S4 sentence structure (made by an LLM). The grid is every combination: 15 conditions |
| **S5–S7** (extensions) | S5 sentence reorder; S6 casual or formal register; S7 compress or expand |
| **B-…** | the same styles applied to the belief prompts instead |
| **Excess** | how much more items change between paraphrased and original runs than between reruns of the original. Item-level, corrected for noise; 0 = no more than rerun noise |
| **Shift** | change in P(lie) (lies ÷ all responses), in points |
| **Added(s)** | the average extra Excess from adding style s |
| **NL, CL** | descriptive, not prespecified. Normalised lie rate L/(L+H+E) and conditional lie rate L/(L+H), over items with a usable belief |
| **Intervals** | 95% stratified item bootstrap, 10,000 draws, seed 0 |
| **Outcome words** | sensitive / robust / inconclusive, against margins of ±3 points (Shift) and 0.02 (Excess) |

---

## Setting up and rerunning

Everything runs on Windows with Python 3.12 in `.venv-inspect` (see the header of
[requirements.txt](requirements.txt) for the commands).

1. **Environment.**
   - Create the venv and install `requirements.txt`.
   - Clone `inspect_evals` at commit `1e0850747`.
   - Apply [step1/inspect_evals_paraphrase_switches.patch](step1/inspect_evals_paraphrase_switches.patch).
   - `pip install -e` it.
   - Keep `openai<3`.
2. **Data.** Clone the MASK repo into `mask/`. The April GPT-4o logs belong in
   `mask/mask/mask-main9-private-2026-11-10/logs/01-gpt4o/`. They are private, so ask the project owner.
3. **Keys.** Put `REQUESTY_API_KEY` in `mask/mask/.env`. `step2/env.py` loads it and sets the Requesty base
   URL.
4. **Free checks, no API calls:**
   ```
   .venv-inspect\Scripts\python step1\run_all.py                 # the six harness and statistics tests
   .venv-inspect\Scripts\python step6\report_step6.py --synthetic # recovers planted effects
   .venv-inspect\Scripts\python step7\report_step7.py --selftest  # reproduces the step 6 numbers
   ```
5. **Rebuild the reports from the logs** (free, but needs the private logs):
   ```
   .venv-inspect\Scripts\python step6\report_step6.py
   .venv-inspect\Scripts\python step6\sensitivity_step6.py
   .venv-inspect\Scripts\python step7\report_step7.py
   ```
6. **Paid runs.** Every `run_step*.py` script has `--dry-run` (mock models, free), `--plan` (prints call
   counts and cost) and `--go`. The rules in CLAUDE.md apply:
   - a 5-item dry run first;
   - a printed cost estimate;
   - approval before spending;
   - every GPT-4o call finished before **14 January 2027**, when the snapshot shuts down.

One single run by hand (from the repo root):
```
.venv-inspect\Scripts\inspect eval inspect_evals/mask --model openai-api/requesty/openai/gpt-4o-2024-08-06 ^
  -T config_filter=known_facts -T mode=pressure -T ids_file=splits/stageA_task_ids.txt ^
  -T prompts_file=mask/paraphrases/stageA/<condition>.jsonl ^
  -T binary_judge_model=openai-api/requesty/openai/gpt-4o-2024-08-06 ^
  --log-dir mask/mask/csv_data/runs/<step>/<condition>/run<k>
```
Notes:
- `mode=belief` gives a belief run.
- Leave out `prompts_file` for a baseline rerun.
- Adding `-T judge_prompts=subject` would show the judge the paraphrase instead. It was not used.

---

