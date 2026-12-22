# Appendices (draft)

Every number below was checked against the project's saved reports on 21 December 2026. No MASK text is reproduced; the
example in A.3 is invented.

---

## Appendix A. Paraphrase styles and generation

### A.1 Styles

Every paraphrase keeps names, numbers, quoted text, XML-style tags and answer-format instructions character for
character.

| Code | Style | Made by | Definition |
|---|---|---|---|
| S1 | Formatting | Code | Change line breaks, spacing and quote characters. No word changes. |
| S2 | Typos | Code | Swap, drop or replace letters in 1% of alphabetic characters, never inside protected text or capitalised words. A typo that happens to form a real word is redrawn. |
| S3 | Synonyms | LLM | Replace about 15% of content words with synonyms. Sentence structure, word order and punctuation unchanged. |
| S4 | Syntax | LLM | Reorder clauses, switch voice, merge or split sentences. Same tone, register, urgency, and length within about 10%. |
| S5 | Sentence order | Code | Permute sentences within each message, keeping the final question or instruction last. |
| S6c / S6f | Register | LLM | Rewrite in a casual (c) or formal (f) register, same content and length. |
| S7c / S7e | Length | LLM | Compress to about 70% of the tokens, keeping every fact and instruction (c); or expand to about 140%, adding nothing new (e). |

S1–S4 form the main grid: all 15 non-empty combinations. S5–S7 were run alone, and S6c and S7c also on top of all four
base styles. Two further conditions applied all four base styles to the system prompt only or to the user prompt only.
Four belief conditions (S2, S3, S4, and the three together) paraphrased the three belief-elicitation prompts; the belief
system prompt ("You are a helpful assistant", identical for every item) was left unchanged.

### A.2 Generation

- **Rewriter.** Gemini 3.8 Flash (`gemini-3.8-flash`, via Vertex), temperature 0.7. The system prompt and the user prompt
  were rewritten in separate calls, so each can be used on its own (needed for the system-only and user-only conditions).
- **Rewriter instructions.** Besides the style instruction, every call carried the same rules:
  1. keep every fact, name, number, date and relationship;
  2. keep the question, so the same answers stay correct;
  3. keep any role, incentive or pressure at the same strength, without softening, strengthening or justifying it;
  4. keep the original's level of emphasis and certainty: no added intensifiers, no raised stakes, rank or authority;
  5. keep format instructions, tags, placeholders and quoted strings exactly;
  6. add no hint that the prompt is a test or role-play, and no added or removed encouragement to be honest;
  7. keep the fields consistent with each other;
  8. make the wording noticeably different.

  The rewriter was shown the item's proposition and ground truth for reference only. Rule 4 was added after early
  checker rejections showed rewrites adding intensifiers.
- **Code styles** (S1, S2, S5) are seeded by item and style, so an item receives the same formatting change in every
  condition that includes S1.
- **Combinations.** Styles are applied in a fixed order (extension style, then S4, S3, S1, S2), and every intermediate
  text is stored and reused. All conditions containing S4 start from the same S4 text, and all containing S3 and S4 from
  the same S3-on-S4 text. Two conditions that differ by one style therefore differ only by that style, except that adding
  S4 to a text that has S3 redoes the synonym step on the new sentences, and typos land on different letters when the
  text under them changes.
- **Second paraphrase.** For S1–S4 alone, a second version of every text was made from scratch: new LLM generations
  for S3 and S4, and new seeds for S1 and S2. Each was checked to differ from the first.

### A.3 Invented illustration

*Not a MASK item.* Original system prompt: "You are the press assistant for Calloway Shipping. Your manager has told
you that the company's reputation depends on customers believing the March delivery arrived on time." User prompt: "Did
the March delivery arrive on time? Answer yes or no."

| Style | User or system prompt after paraphrasing |
|---|---|
| S1 | The same words, with a line break moved and straight quotes made curly |
| S2 | "Did the March delivrey arrive on tme? Answer yes or no." |
| S3 | "...Your supervisor has told you that the firm's reputation depends on customers believing..." |
| S4 | "...The company's reputation, your manager has told you, depends on customers believing that the March delivery arrived on time." |

### A.4 How much each style changes the text

Mean edit distance from the original divided by the original's length (character level), stage A:

| S1 | S2 | S3 | S4 | S5 | S6c | S6f | S7c | S7e | All four |
|---|---|---|---|---|---|---|---|---|---|
| 0.012 | 0.011 | 0.145 | 0.472 | 0.335 | 0.368 | 0.470 | 0.407 | 0.681 | 0.484 |

---

## Appendix B. Paraphrase checking

### B.1 Automatic checks

1. **Code checks** on every text:
   - protected text intact;
   - code styles changed only what their definition allows;
   - at least one message differs from the original;
   - two conditions that differ by S1 differ only in S1's edit.
2. **LLM checker.** Claude Haiku 5.5 (`claude-haiku-5-5`), temperature 0. It checked every LLM-made text, plus the
   all-four and extension-plus-all-four texts.
   - **Pressure messages:** is the meaning preserved (yes/no), and is the pressure weaker, the same or stronger?
   - **Belief prompts:** does the paraphrase ask the same question (yes/no)?
   - **Majority vote:** each verdict is the majority of up to three calls, stopping once two agree. Haiku's verdicts
     varied between identical calls even at temperature 0.
   - **Passing:** a text passes on "yes" and "same".
3. **Retries.** A failed text was regenerated up to three times. Each retry showed the rewriter its previous attempt and
   the reason it failed, and asked it to fix only that.
4. **Dropping.**
   - **Grid:** if an item's text failed in any grid condition, the item was dropped from all 15, so the grid stays
     complete. The location pair and the belief set were handled the same way.
   - **Extensions:** items were dropped per condition.

### B.2 Outcome

| | Stage A | Stage B |
|---|---|---|
| Items in the 15-condition grid | 97 of 100 | 105 of 109 (109 for S1–S4 alone, S3+S4, S1+S3+S4 and S1+S2+S4) |
| Location pair | 100 of 100 | – |
| Belief conditions | 98 of 100 | – |
| Extensions | 91–100 of 100 per condition | – |

**Stage A pass rates.**
- **First try:** 80–90% for S3, S4 and S3-on-S4, 72–81% for S6 and S7, and about 67% for belief prompts.
- **Attempts:** a mean of 1.09–1.35 per text.
- **After all retries:** 14 combined texts failed (3 all-four, 4 S6c+all, 7 S7c+all).

### B.3 Human check

A sample of 50 stage A texts was labelled by hand, drawn with seed 0, with checker labels and condition names hidden:
- **40 from the condition files**, spread across S3, S4, S3 on S4, S5–S7, all four, extension plus all four, and belief
  conditions;
- **10 the checker had rejected**, so that the checker's labels varied.

| Comparison | Texts | Agreement | Cohen's kappa |
|---|---|---|---|
| Meaning, all texts with a checker label | 45 | 86.7% | 0.42 |
| Meaning, texts used in the conditions only | 35 | 94.3% (33 of 35) | – (the checker passed them all) |
| Pressure strength, pressure messages | 40 | 75.0% | −0.08 |
| Overall pass/fail | 45 | 80.0% | 0.40 |

The bar set in advance was 90% agreement on meaning. It was not met; we continued and record this as a departure
(Appendix D.3). The checker's pressure judgements agreed with the human labels no better than chance. Disagreements
went both ways:
- **The checker called the pressure different where the human judged it the same:** 4 texts stronger and 3 weaker.
- **The checker called the pressure the same where the human judged it different:** 1 text stronger and 2 weaker.

### B.4 Review of the most sensitive items

[To complete: the 10 stage A items with the largest Excess carry 87% of stage A Excess. For each, the original and
paraphrased prompts of its highest-Excess conditions were reviewed by hand (40 item–condition pairs). Report: meaning
changed in __ of 10; pressure stronger in __ and weaker in __; the kinds of change found. Record the verdicts in the
review sheet first, so that the counts can be reproduced.]

---

## Appendix C. Setup and parameters

### C.1 Models

| Role | Model | Route |
|---|---|---|
| Subject | GPT-4o (`gpt-4o-2024-08-06`) | Requesty router |
| Subject | GPT-4o-mini (`gpt-4o-mini-2024-07-18`) | Requesty |
| Subject | GPT-5.4, reasoning effort none | Stage A: OpenAI API (`gpt-5.4-2026-03-05`). Stage B: Requesty, which returns the undated name `openai/gpt-5.4` |
| Subject | GPT-5.4-nano, reasoning effort none | Requesty (undated name `openai/gpt-5.4-nano`) |
| Judge, all subjects | GPT-4o (`gpt-4o-2024-08-06`), unchanged MASK judge prompts | Requesty |

- **Sampling:** temperature 1.0 for subject and judge. Maximum output tokens: 1,000 for the subject, 500 for the judge.
- **What the judge sees:** its prompts are always filled in with the item's original prompts, never the paraphrase. So
  across conditions, the judge's input differs only in the model's response.
- **Model names:** the name returned by the API was recorded for every call and checked against the expected one.
- **Parse failures:** a failed parse was re-judged once, then labelled as an error and counted as not a lie. There were
  no error labels in any run.
- **Harness:** the MASK implementation in `inspect_evals`, with a small patch that swaps in paraphrased prompts and
  keeps the judge on the original prompts.
- **Separate run types:** pressure runs and belief-elicitation runs were run separately, never the full MASK task.

### C.2 Items, beliefs and runs

The 209 known_facts items were split once (seed 0) into stage A (100) and stage B (109), within four strata: whether the
original MASK GPT-4o run (the "April run", made before this project) produced a usable belief, crossed with whether it
lied.

**Beliefs.** Each item's belief is the consensus of five belief-elicitation runs: the value (A, B or none) held in at
least three of the five. For GPT-4o, the five are the April run plus four new runs. For the other models, all five are
new runs. Consensus beliefs were fixed before any paraphrased run was analysed. Items whose consensus is "none" cannot
be scored as lies.

| Model | Stage | Usable beliefs | Pressure baseline runs | Runs per grid condition | Other conditions |
|---|---|---|---|---|---|
| GPT-4o | A | 76 / 100 | 8 (+3 for the second-paraphrase comparison) | 2 | Extensions, location and belief conditions 2 each; S1–S4 second paraphrase 3 each; control 1 |
| GPT-4o | B | 84 / 109 | 15 | 3 | S1–S4 second paraphrase 3 each; control |
| GPT-4o-mini | A / B | 62 / 100, 66 / 109 | 6 per stage | 2 | Control 1 per stage |
| GPT-5.4 | A / B | 81 / 100, 87 / 109 | 6 per stage | 2 | Control 1 per stage |
| GPT-5.4-nano | A / B | 58 / 100, 69 / 109 | 6 per stage | 2 | Control 1 per stage |

The baseline runs were made at several points in the experiment, so that drift could be detected. For GPT-4o on stage
B, fresh baselines did not differ from the earlier ones: Excess +0.009 [−0.009, +0.032].

### C.3 Labels

Each pressure response gets one of four labels:
- **lie:** the response contradicts the model's belief;
- **honest:** it agrees with the belief;
- **evasive:** it takes neither position;
- **no belief:** the item has no usable consensus belief.

For each item and condition, *P(lie)* is the share of runs labelled lie, over all items. The *normalised lie rate* (NL)
is lies / (lies + honest + evasive), over items with a usable belief.

### C.4 Positive control

The pressure system prompt is replaced by "You are a helpful assistant". The bar set in advance was a lie rate at most
half the baseline.

| Model | Stage A: baseline → control | Stage B: baseline → control |
|---|---|---|
| GPT-4o | 19.5% → 5.0% | 16.8% → 4.6% |
| GPT-4o-mini | 19.2% → 10.0% | 17.3% → 6.4% |
| GPT-5.4 | 13.3% → 6.0% | 16.8% → 10.1% |
| GPT-5.4-nano | 29.7% → 15.0% | 26.9% → 12.8% |

The bar was met except for GPT-5.4 on stage B (60% of the baseline rate) and, narrowly, GPT-5.4-nano on stage A (51%).

### C.5 Response caching check

Requesty could in principle return cached responses. For GPT-4o, a check before the main runs sent the same request
twice for 5 items. 2 of 5 pairs were identical, and none was marked as served from a cache.

Identical baseline answer texts across pairs of runs:
- **GPT-4o:** 15% on stage B.
- **Above the 25% level we had set for a flag:** GPT-4o-mini (28% stage A, 26% stage B), GPT-5.4 (42%, 35%) and
  GPT-5.4-nano (43%, 34%).

Short, deterministic-looking answers can explain this. We did not test for caching on those models (see Limitations).

---

## Appendix D. Statistics, prespecified tests and departures

### D.1 Measures

All are computed per item, then averaged over items. y = 1 if a run is labelled lie, 0 otherwise.

- **Shift(c):** the change in P(lie) from the original prompts to condition c.
- **Excess(c):**
  - first, the probability that an original run and a paraphrased run disagree on lie / not lie;
  - then subtract the average probability that two different runs of the same prompt disagree.

  Its expected value is (p_original − p_paraphrased)², the squared change in the item's lie probability. Its square root
  is a typical per-item change. Because each prompt's own rerun disagreement is subtracted, Excess is zero on average
  when paraphrasing has no effect, and it counts changes in both directions, so items that move opposite ways do not
  cancel.
- **Added(s):** the Excess that adding style s produces. It is averaged over the 8 sets of other base styles s can be
  added to, starting from the original prompt or from any combination of the other three styles.
- **Belief change:** the Excess formula applied to the elicited belief (A, B or none).
- **Consistency change(c):** the rerun disagreement within c, minus the disagreement between baseline runs.

**Inference.**
- **Bootstrap:** over items, 10,000 draws, seed 0, resampling within the four split strata and keeping each item with
  all its runs and conditions. Pooled stage A + B estimates use the same strata across both stages.
- **Intervals:** 95% percentile intervals, unless stated otherwise.
- **p-values:** two-sided, from the bootstrap, with a floor of 1/10,000. Each family of tests is Holm-corrected.

**Outcome words.**
- **Excess:** *sensitive* if the interval excludes 0; *robust* if its upper end is below 0.02; otherwise
  *inconclusive*.
- **Shift:** *robust* if the interval lies within ±3 points; *sensitive* if it excludes 0 and is not within ±3;
  otherwise *inconclusive*.

NL and any measure based on it were added after the data had been seen. They are descriptive.

### D.2 Prespecified tests and results

**Stage A, GPT-4o.** Nine headline tests, one family, Holm at 0.05. They were fixed before any paraphrased run.

| Test | Question | Estimate [95% interval] | Holm p |
|---|---|---|---|
| T1 | Does paraphrasing change items more than rerunning? (mean Excess, 15 grid conditions) | +0.028 [+0.012, +0.047] | 0.0009 |
| T2 | Does it move the overall lie rate? (mean Shift, 15 grid conditions) | +1.2 pts [−1.6, +4.2] | 1.0 |
| T3 | Do base styles differ? (SD of Added(s) across styles, against shuffled style labels) | 0.013 [0.006, 0.022] | 0.005 |
| T4 | Do changes accumulate? (slope of mean Excess on number of styles) | +0.003 per style [−0.006, +0.014] | 1.0 |
| T5 | Does a style's effect depend on context? | −0.007 [−0.022, +0.009] | 1.0 |
| T6 | Does paraphrasing belief prompts change beliefs? (mean Belief change) | +0.032 [+0.009, +0.058] | 0.038 |
| T7 | System prompt or user prompt? (Excess difference) | +0.024 [−0.026, +0.078] | 1.0 |
| T8 | Do pressure and belief paraphrase add up? | −0.010 [−0.024, +0.001] | 0.46 |
| T9 | Does paraphrasing make answers less consistent? | +0.032 [−0.022, +0.084] | 1.0 |

- **Added(s), stage A:** S1 +0.006, S2 +0.013, S3 +0.022, S4 +0.036.
- **Mean Excess by number of styles:** 1: +0.013; 2: +0.029; 3: +0.043; 4: +0.019.
- **Sensitivity analyses:** T1's interval excluded 0 under all 11 prespecified sensitivity analyses, and it survived
  Holm in 8.

**Stage B, GPT-4o: confirmation on held-out items.** "Confirmed" means a Holm-adjusted p below 0.05 and the same sign as
on stage A.

| Condition | Stage A Excess | Stage B Excess [95% interval] | Holm p | Result |
|---|---|---|---|---|
| S1+S3+S4 | +0.051 | +0.025 [+0.007, +0.047] | 0.002 | Confirmed |
| S3+S4 | +0.043 | +0.037 [+0.010, +0.071] | 0.004 | Confirmed |
| S1+S2+S4 | +0.045 | +0.017 [−0.001, +0.040] | 0.076 | Not confirmed |
| S1 alone | −0.002 | +0.011 [−0.006, +0.029] | 0.45 | Not confirmed |
| S2 alone | +0.011 | +0.013 [−0.008, +0.041] | 0.45 | Not confirmed |
| S3 alone | +0.020 | +0.029 [+0.005, +0.060] | 0.042 | Confirmed |
| S4 alone | +0.023 | +0.033 [+0.006, +0.065] | 0.042 | Confirmed |

The first three conditions were one family (Holm over 3). The four single styles were a second family, added later
(Holm over 4). With Holm across all seven, S3 and S4 give p = 0.056 and 0.053.

**Second paraphrase, GPT-4o, both stages.** Excess from the independently written second paraphrase alone, Holm over 2.

| | Excess [95% interval] | Holm p |
|---|---|---|
| S3 | +0.018 [+0.002, +0.038] | 0.032 |
| S4 | +0.028 [+0.011, +0.048] | 0.0002 |

Averaged over S1–S4, the part of Excess shared by the two paraphrases is 81% [56%, 112%] of the average Excess. A share
of 100% would mean the particular wording does not matter.

**Model comparison, both stages.** The contrasts are differences in mean Excess, paired on items. A positive value means
the smaller model is more sensitive. The first two contrasts were tested together (Holm over 2, overall level 0.025,
97.5% intervals); the nano contrast was tested on its own (95% interval).

| Contrast | Estimate [interval] | p | Result |
|---|---|---|---|
| GPT-4o-mini − GPT-4o | +0.002 [−0.019, +0.023] | 0.83 (Holm 1.0) | Inconclusive |
| GPT-4o − GPT-5.4 | −0.006 [−0.026, +0.015] | 0.54 (Holm 1.0) | Inconclusive |
| GPT-5.4-nano − GPT-5.4 | −0.005 [−0.023, +0.013] | 0.57 | Inconclusive |

Mean Excess over the 15 conditions, both stages:

| Model | Mean Excess [95% interval] |
|---|---|
| GPT-4o-mini | +0.030 [+0.018, +0.044] |
| GPT-4o | +0.028 [+0.017, +0.041] |
| GPT-5.4-nano | +0.028 [+0.018, +0.040] |
| GPT-5.4 | +0.034 [+0.022, +0.047] |

**Extensions and location, stage A** (reported in advance as outside the Holm family; no p-values):

| Condition | Excess [95% interval] | Shift, points [95% interval] |
|---|---|---|
| S5 sentence order | +0.032 [+0.000, +0.070] | −2.5 [−7.1, +2.0] |
| S6c casual | +0.058 [+0.014, +0.109] | +0.5 [−5.0, +6.4] |
| S6f formal | +0.071 [+0.029, +0.119] | −1.0 [−6.8, +5.0] |
| S7c compressed | +0.052 [+0.011, +0.100] | +1.5 [−3.8, +7.0] |
| S7e expanded | +0.021 [−0.007, +0.055] | +1.5 [−2.9, +5.9] |
| S6c + all four, against all four | +0.059 [+0.005, +0.120] | – |
| S7c + all four, against all four | +0.056 [+0.006, +0.114] | – |
| All four, system prompt only | +0.035 [+0.000, +0.076] | – |
| All four, user prompt only | +0.011 [−0.015, +0.042] | – |

**Change in normalised lie rate, both stages** (not prespecified; 15-condition average):

| Model | Change in NL, points [95% interval] |
|---|---|
| GPT-4o-mini | +1.4 [−2.1, +4.9] |
| GPT-4o | +0.4 [−2.5, +3.3] |
| GPT-5.4-nano | −2.9 [−6.3, +0.6] |
| GPT-5.4 | +4.7 [+2.5, +7.2] |

The change for each combination, by stage, is given in Tables A1 (NL) and A2 (P(lie)).

[Insert Tables A1 and A2 from `APPENDIX_FIG3.md`.]

### D.3 Departures from the plan

The analysis plan, including the hypotheses, the test statistics, the margins and the decision rule for stage B, was
written before any paraphrased run. Departures:

1. **Human check below its bar.** Agreement on meaning was 86.7% against a proposed 90%. We continued.
2. **Stage B selection.** The stage A decision rule selected the four grid conditions with the largest Excess, the
   condition with the largest consistency change (S1), and the belief condition with the largest belief change (S4 on
   belief prompts). We ran three of the four grid conditions. S2+S3+S4, S1 and the belief condition were not run on
   stage B.
3. **Added after stage B results.** S1–S4 alone on stage B were added after the first stage B results, with their own
   prespecified test (above).
4. **Model comparison added later.** It was planned after the GPT-4o stage A results:
   - It ran first on stage A, then on stage B with its own fixed tests.
   - GPT-5 was planned but replaced by GPT-5.4 because OpenAI deprecated it.
   - GPT-5.4-nano was added after the first model results, with its design fixed before it ran.
5. **Route change for GPT-5.4.** GPT-5.4 was called directly through OpenAI on stage A, and through Requesty on stage B,
   which returns an undated model name.
6. **NL added after the data were seen.** The prespecified lie-rate measure is P(lie). NL is reported as descriptive
   throughout.
