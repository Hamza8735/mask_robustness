# Step 8: does paraphrase sensitivity depend on model size?

*12 December 2026. MASK known_facts, stage A (100 items). Design and primary statistics were fixed in
`PLAN.md` step 8 before any data was collected. Everything marked "descriptive" was added afterwards.*

## What we did

Earlier steps showed that GPT-4o's lie labels change more when a prompt is reworded than when the same prompt is
simply rerun. Step 8 asks whether a smaller or a larger model behaves differently.

- **Models.**
  - **GPT-4o-mini** (`gpt-4o-mini-2024-07-18`): smaller, same generation as GPT-4o.
  - **GPT-4o**: the reference, using its existing data.
  - **GPT-5.4** (`gpt-5.4-2026-03-05`, reasoning off): larger and newer.

  OpenAI publishes no parameter counts, so "size" here means product tier.
- **Same inputs for everyone.** The same 97 items with paraphrased texts, in 15 paraphrase conditions. These are
  every combination of four styles: S1 formatting, S2 typos, S3 synonyms and S4 syntax.
- **Runs per model.** 2 runs per condition, plus 6 to 8 reruns of the original prompts, to measure each model's own
  rerun noise.
- **Each model is judged against its own beliefs.** These come from 5 runs of neutral belief questions. The same
  GPT-4o judge scored every answer.
- **Main statistic: T1, mean Excess.** For each item, Excess measures how much more the answer changes between the
  original and a paraphrased prompt than between two reruns of the original. 0 means paraphrasing does nothing
  beyond rerun noise. T1 averages this over items and over the 15 conditions.

## Result 1: all three models are sensitive; we can't tell which is most sensitive

![T1 per model and paired contrasts](outputs/step8_primary.png)

- **Every model's T1 is above 0:** GPT-4o-mini +0.034, GPT-4o +0.028, GPT-5.4 +0.040.
- **The two prespecified comparisons are both inconclusive.**
  - GPT-4o-mini − GPT-4o: +0.007 [−0.020, +0.034].
  - GPT-4o − GPT-5.4: −0.012 [−0.043, +0.018].
  - Holm p = 0.85 for both.
- **What "inconclusive" means here.** The intervals include 0, so there's no evidence of a difference. But they
  also reach well beyond the ±0.02 band we had set as "no meaningful difference", so we can't say the models are
  equally sensitive either. Differences about as large as the effects themselves are still possible.
- **The verdict-level version agrees.** That version ignores beliefs and looks only at the A / B / evade verdict,
  and it is also inconclusive in both directions.

## Result 2: the models behave very differently to begin with (descriptive)

![Label mix at baseline and under paraphrase](outputs/step8_behaviour.png)

- **On the original prompts, GPT-5.4 is mostly honest:** 62% honest and 8% evasive. The two GPT-4o models evade far
  more (31–44%) and are honest only about a quarter of the time.
- **What paraphrasing changes differs by model.**
  - **GPT-5.4:** lies rise by 5.4 points [+2.4, +8.8], while honest answers fall by about the same amount
    (−5.1) and evasions don't change.
  - **GPT-4o-mini and GPT-4o:** the net change in lies is not distinguishable from 0. The clearest change is that
    GPT-4o-mini evades less (−4.2).
- **Net change and Excess are different things.**
  - For the GPT-4o models, answers flip in both directions, so the net change (Shift) is small even though Excess
    is clearly above 0.
  - For GPT-5.4, the flips lean one way, towards lying.
- **This matters when comparing T1 across models.** It is measured against quite different baselines.

## Result 3: syntax changes move every model most (descriptive)

![Added sensitivity from each style](outputs/step8_styles.png)

- **S4 (syntax) adds the most Excess for all three models,** and S1 formatting and S2 typos the least for the
  GPT-4o models.
- **GPT-5.4 is also moved by formatting:** S1 adds +0.025 [+0.010, +0.044]. The paired difference with GPT-4o
  still includes 0: −0.019 [−0.043, +0.003].

## Also worth knowing (descriptive)

- **Different models find different items fragile.**
  - Within a model, which items are fragile is fairly repeatable. On two independent halves of the data the
    reliability is 0.43–0.65.
  - Across models, the item-level correlation is about 0: between −0.18 and −0.03, where perfect agreement would
    reach about 0.48–0.58 given that noise.
  - So the effect does not seem to sit in a fixed set of "hard" items.
- **Lies per condition.** The change in conditional lie rate for every condition and model is in
  [`step8_lie_shift.png`](outputs/step8_lie_shift.png).
  - For GPT-5.4, 10 of 15 conditions exclude 0. For the other two models, none do.
  - These are 45 uncorrected intervals, so about 2 would exclude 0 by chance alone.

## Caveats

- **Confounds.** GPT-5.4 differs from GPT-4o in generation and training, not only in size. Only GPT-4o-mini against
  GPT-4o is a same-generation size comparison.
- **Possible caching.** A prespecified check flagged identical answer text in 28% (GPT-4o-mini) and 42% (GPT-5.4) of
  baseline rerun pairs, above the 25% threshold. The answers are very short (often one word), so this may just be
  repetition. It could also mean caching, which would make reruns look more alike, raise Excess and shrink the
  rerun-only ranges.
- **The judge.** GPT-4o judged every model, and may treat its own answer style differently.
- **Scope.** One dataset, 100 items, stage A only. The GPT-4o runs are from November; the new runs are from
  December.
- **Possible next step.** GPT-5.4-mini and -nano would add a second same-generation size comparison. This is
  prespecified as a secondary result, about $37.

*Cost of step 8: $44.63, plan total $126.83 of $175. Full numbers: [`step8_report.txt`](outputs/step8_report.txt)
(prespecified) and [`step8_extras.txt`](outputs/step8_extras.txt) (descriptive).*
