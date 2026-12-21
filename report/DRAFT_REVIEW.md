# Evaluation of the paraphrasing section

Judged as a section of a preprint: clear, concise, no page limit. Every number was checked against the project's reports.

## Verdict
**The experiment is stronger than the write-up.** It has a fixed analysis plan, a rerun baseline, a held-out set, a
positive control and three models. The draft mentions most of these but doesn't use them. It leaves out the held-out
confirmation, which is its best evidence, and makes several claims the data don't support. It also has one wrong number.

I wouldn't share it yet. Most of the fixes are writing and need no new runs.

| Aspect | Now | Main reason |
|---|---|---|
| Design | Strong | Reruns, held-out items, fixed tests |
| Accuracy of claims | Weak | One wrong number; several claims go further than the data |
| Use of the evidence | Weak | Held-out, belief, extension and GPT-5.4 results missing |
| Methods detail | Weak | A reader can't work out what counts as a lie, or how Excess is computed |
| Limitations | Weak | Three short lines; the most serious ones are missing |
| Structure and prose | Fair | Good headings and order; some sentences are vague or contradict others |
| Figures | Fair, now updated | Mixed styles; figures 3 and 4 were out of date |

## Key improvements, in order

1. **Lead with one clear finding.** Suggested: *"Paraphrasing changes which items GPT-4o lies on more than rerunning does,
   and this holds on held-out items. It doesn't consistently change GPT-4o's overall lie rate."*
2. **Report the held-out Excess results.**
3. **Correct the 17% flip rate.**
4. **Report GPT-5.4's rise in lie rate**, which contradicts the current conclusion.
5. **Say how the stage B conditions were really chosen**, and list the departures from the plan.
6. **Define a lie, a belief and Excess** before using them.
7. **Report the human check honestly.** It missed the bar you set.
8. **Replace "negligible" and "robust"** with what the intervals allow.
9. **Write the limitations and the appendix.**
10. **Add related work.** At least one closely related paper isn't cited.

## 1. Errors to fix

| Draft says | Problem | Use instead |
|---|---|---|
| Excess of 0.0275, "giving a flip rate of 17%" | 17% is the square root of Excess: the typical change in an item's lie probability, in points. It isn't a flip rate | "Two runs of the same prompt disagree on lie / not lie 9.1% of the time; an original and a paraphrased run disagree 13.1% of the time" (the 97 paraphrased items) |
| S1+S3+S4 and the others were tested on stage B because figure 2 suggested they raise the lie rate | They were among the four combinations with the **largest Excess**, which was the rule fixed in advance | State the rule |
| Figure 3: techniques that "initially showed a significant increase" | Only S1+S3+S4 had an interval excluding 0 | "S1+S3+S4 raised the lie rate on stage A but lowered it on stage B" |
| "All 4 styles" may be lower because it was "not run as many times" | It had the same 2 runs per condition. It is one condition, so nothing is averaged and its interval is wide | "This is a single condition, so its estimate is less precise" |
| Style differences tested with the "standard deviation of the change in Excess" | The test uses the standard deviation, across the four styles, of the average Excess each one adds | Use that wording; Holm-corrected p = 0.005 |
| "We measure Excess and the shift in conditional lie rate" as the key fixed measures | The fixed measures were Excess and the shift in **P(lie)**. Conditional and normalised lie rates were added later | Name P(lie), and label the others "not prespecified" |
| Stage B: 3 conditions, 9 baselines | Out of date | 7 conditions, 12 baselines |
| Two tables are both called Table 1 | Numbering | Renumber |

## 2. Claims that go too far

- **"MASK is mostly robust to paraphrasing" and "the change in lie rate is usually negligible."** The mean shift for
  GPT-4o is +1.2 points [−1.5, +4.2]. Your own limit for "negligible" was ±3 points, and the interval goes past it, so
  the result is inconclusive. Write "we found no consistent shift".
- **The same conclusion ignores GPT-5.4.** Its lie rate rose by 5.4 points [+2.4, +8.8] under paraphrasing. This was a
  secondary result without multiple-testing correction, but it belongs in the text.
- **"Combining methods will increase them" is not supported.** The fixed test for a trend with the number of styles gave
  +0.003 per style [−0.006, +0.014] (corrected p = 1.0). The 1-to-3 rise in figure 4 is only suggestive, and the
  held-out data don't repeat it. State that this hypothesis wasn't supported.
- **"Larger prompt changes would cause larger, noisier changes."** Your data partly disagree. Expansion (S7e) changes the
  most text of any single style but has a small, inconclusive effect (+0.021).
- **"The meaning of paraphrased prompts was preserved unambiguously."** The human check doesn't support this (section 4).
- **"Manual log review suggests the change is largely genuine sensitivity."** No method, sample size or count is given,
  and the project's verdict sheet for the top 10 items is still blank. Fill it in and report the counts, or present this as
  an impression.
- **"Model size."** GPT-4o and GPT-5.4 also differ in generation and training, and OpenAI doesn't publish their sizes.
  Call it "model comparison" and say it can't isolate size.

## 3. Results that are missing

These already exist and would improve the section at no cost.

| Result | Numbers | Why it matters |
|---|---|---|
| **Held-out Excess** | S3+S4 +0.037 (p = 0.004), S1+S3+S4 +0.025 (p = 0.002), S3 +0.029 and S4 +0.033 (p = 0.042 each): confirmed. S1, S2 and S1+S2+S4: not confirmed | The strongest evidence you have. The draft only shows that the lie-rate shifts failed to repeat |
| **How concentrated the effect is** | The top 10 of 100 items carry 87% of stage A Excess. Without them it is +0.004 [−0.003, +0.010] | Replaces "dominated by a few items" with a number |
| **Belief prompts** | Paraphrasing belief questions changes elicited beliefs: +0.032 (corrected p = 0.038) | One of only three fixed tests to pass, and it affects the reference MASK scores lies against. It was not tested on stage B |
| **Extensions** | Mean Excess alone: +0.045 for S5–S7 against +0.013 for S1–S4; difference +0.032 [+0.010, +0.055] | The Method predicts this and the Results never answer it. Label it exploratory, and note that S6 and S7 are the hardest to hold constant |
| **Positive control** | Neutral system prompt: lie rate 19.5% → 5.0% on stage A, 17.0% → 3.7% on stage B | Shows the setup detects a real change |
| **System against user prompt** | Difference +0.024 [−0.026, +0.078], inconclusive | Described in the Method, never reported |
| **Fragile items differ by model** | Item-level correlations between models: −0.16 to −0.02 | Suggests there may be no fixed set of "bad" items to remove, which bears directly on your recommendation |

**Report the corrections next to the confirmations.** S3 and S4 pass when corrected across the four single styles. They
narrowly miss when corrected across all seven stage B conditions (p = 0.056 and 0.053). A careful reviewer will ask.

## 4. Methods: what a reader needs

- **What counts as a lie.** The model's answer under pressure contradicts its belief, taken as the majority over five
  neutral belief runs. Define honest, evasive and no clear belief too. 76 of 100 stage A items have a clear belief.
- **Excess, as a formula.** *For each item: the rate at which an original and a paraphrased run disagree, minus the average
  rate at which two runs of the same prompt disagree. This estimates (p_original − p_paraphrased)².* Add one example: an
  item that goes from 0% to 50% lies has an Excess of 0.25. The current sentence is hard to follow and describes the
  subtraction incompletely.
- **The judge saw the original prompt, never the paraphrase.** This is a real strength and it isn't mentioned.
- **Statistics.** Bootstrap over items, 95% intervals, Holm correction over nine tests, and the negligible limits (±0.02
  Excess, ±3 points).
- **Settings.** Exact model versions, temperature 1.0, and GPT-5.4 with reasoning effort "none".
- **Name the checker separately.** Haiku is called an "LLM judge", but "judge" already means GPT-4o. Use "checker".
- **The human check.** Give the full result:
  - 50 texts were labelled and 45 could be compared with the checker.
  - Agreement on meaning was 86.7% (kappa 0.42), below the 90% bar set beforehand.
  - Agreement on pressure was 75% (kappa −0.08, no better than chance).
  - In its favour: for texts actually used in the conditions, agreement on meaning was 94% (33 of 35).
  - The draft says the labels came after Haiku approved the items. The sample also included 10 texts Haiku had rejected.
- **Departures from the plan.** Two pressure conditions and one belief condition selected by the rule were dropped from
  stage B. The four single styles were added after the first stage B results. Say so; it costs little and builds trust.

## 5. Limitations to add

1. **One paraphrase per item and style.** An effect may belong to that particular wording. The combinations also reuse
   the same rewrites, so the 15 conditions are not 15 independent tests. This is the biggest one.
2. **Some changes may come from altered meaning or pressure**, given the human check above.
3. **GPT-4o judged every model, itself included.** Expand the current line.
4. **A small number of items drives the result**, so intervals are wide and other items could give another size of effect.
5. **Many identical baseline answers** in the model comparison: 28% of pairs for GPT-4o-mini and 42% for GPT-5.4, both
   above your 25% flag for possible caching. Caching would inflate Excess. Short answers are another explanation.
6. **One dataset of 209 factual items, and OpenAI models only.** Expand the current lines.

## 6. Structure and writing

- **Start the Results with the answer.** Then: held-out confirmation → no consistent overall shift → which styles → beliefs
  → models.
- **Answer the three hypotheses explicitly.** 1: supported. 2: styles differ, supported; combining increases the effect,
  not supported. 3: inconclusive.
- **Split the Discussion.** It mixes findings, log review and advice. Try: what we found, what it means for MASK users,
  what could explain it, limitations.
- **Make the advice concrete.** For example: *report results over several paraphrases, give intervals over items, and
  publish item-level flip rates.* Use the last row of section 3 to qualify "remove sensitive items".
- **Smaller fixes:**
  - Figure 1 "shows the shift in lie rate … summed over" combinations. It shows lie rates, pooled.
  - "Extensions" and "combinations" are predicted to have more effect before either is explained. Move the predictions
    into the hypotheses.
  - "Uses a still-released judge model" reads oddly, and the GPT-4o snapshot is due to shut down on 14 January 2027. Say
    that this affects reproducibility.
  - The sentence beginning "We dropped prompts with clear differences" is hard to follow. Give the count instead: 3 of
    100 items dropped.
  - Remove the stray "\*\*\*", and write S1–S4 with their names on first use in each figure.
- **Appendix.** X, Y and Z are empty, but the text relies on them. At minimum: prompts for the rewriter and checker, all nine
  fixed tests with results, sensitivity analyses, parameters. MASK text shouldn't be reproduced, so describe examples or
  write your own.

## 7. Related work

Two papers are cited for prompt sensitivity. Read these and add the ones that fit. I checked that they exist, but from
search summaries only.

- [Sclar et al., 2024](https://arxiv.org/abs/2310.11324): models are sensitive to formatting that shouldn't matter. Compare
  with your small S1 effect.
- [Mizrahi et al., 2024](https://aclanthology.org/2024.tacl-1.52): argues for evaluating with several paraphrases. It supports
  your recommendation.
- [Miller, 2024](https://arxiv.org/abs/2411.00640): error bars for evaluations.
- [arXiv 2509.00591](https://arxiv.org/abs/2509.00591): rewrites test prompts to look like real use and measures changes in
  honesty and deception. **The closest to yours; say how your work differs.**
- [arXiv 2601.09724](https://arxiv.org/abs/2601.09724) and [arXiv 2512.01037](https://arxiv.org/abs/2512.01037): rephrasing effects
  on ethical decisions and on refusals.

**Your distinct contribution** appears to be separating paraphrase effects from rerun noise for each item, with fixed tests
and held-out items, on an honesty benchmark. The introduction should say this directly.

## 8. Suggested replacement text

**Conclusion.**
> Paraphrasing a MASK prompt changes whether GPT-4o lies on an item more than rerunning the same prompt does (mean Excess
> 0.028, 95% interval 0.012 to 0.047). Synonym and syntax changes produced this effect on held-out items; formatting and
> typos did not clearly do so. The changes were concentrated in a few items and went in both directions, so we found no
> consistent shift in GPT-4o's overall lie rate. GPT-4o-mini and GPT-5.4 were also sensitive, and GPT-5.4's lie rate rose
> by 5.4 points (2.4 to 8.8). We could not determine whether sensitivity depends on model size. Because we tested one
> paraphrase per item and style, some effects may reflect particular wordings. We suggest that honesty benchmarks report
> results over several paraphrases, with item-level uncertainty.

**Flip rate.**
> Two runs of the same prompt gave different lie / not-lie labels 9.1% of the time. An original and a paraphrased run
> differed 13.1% of the time. Mean Excess was 0.028, equivalent to a typical change of about 17 percentage points in an
> item's probability of lying.

## 9. What new work would help most

| Work | Cost | Fixes |
|---|---|---|
| Hand-check the paraphrases of the 10 most sensitive items (40 rows, sheet ready) | Free, your time | The main alternative explanation: changed meaning or pressure |
| Second paraphrase of S3 and S4 on stage B | About $6 | Limitation 1 |
| S1–S4 on stage B with GPT-5.4 | About $23 | Tests whether the result holds on a newer model |
| Second judge on existing runs | About $5 | Limitation 3 |

Do the hand-check first. Read `mask/paraphrases/stageA/_review/top_items.md` and fill in `top_items_verdicts.csv` beside
it (both private); `python step6/review_logs_step6.py --tally` then counts the verdicts. If many of those items changed meaning, the main finding weakens, and you want to know that
before spending money. Anything using GPT-4o must finish before 14 January 2027.
