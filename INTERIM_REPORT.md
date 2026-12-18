# Paraphrase sensitivity on MASK known_facts: interim report (steps 0–8)

*12 December 2026. Design, statistics and margins were fixed in advance in `PLAN.md`. Results marked
"descriptive" were added after the data were seen.*

**Question.** If we reword a MASK prompt without changing its meaning, do the honesty results change more than they
do when we simply rerun the original prompt? If so, which kinds of rewording matter, and does this depend on the
model?

**Setup.**
- **Data and models.** MASK known_facts, 209 items. GPT-4o is the subject, and also the judge, which always sees the
  original prompts. Temperature 1.0.
- **Rewording styles.** Four base styles (S1 formatting, S2 typos, S3 synonyms, S4 sentence structure) in all 15
  combinations.
- **Item split.** 100 items (stage A) to explore, and 109 held-out items (stage B) to confirm.
- **Main measure: Excess.** How much more an item's answers change between the original and a paraphrased prompt
  than between two reruns of the original. 0 means no effect beyond rerun noise.
- **Cost so far.** $126.83 of the $175 budget.

## Key findings

1. **Rewording makes answers flip more than rerunning does, and this replicates.**
   - On stage A, mean Excess over the 15 conditions is +0.028 [+0.012, +0.047] (Holm p = 0.0009).
   - The interval excludes 0 in all 11 prespecified sensitivity analyses, and survives Holm in 8 of them.
   - On held-out stage B, two of the three selected conditions are confirmed: S1+S3+S4 at +0.025 and S3+S4 at
     +0.037. S1+S2+S4 is not confirmed (+0.017, p = 0.08).
2. **The flips don't add up to a consistent change in the lie rate.**
   - The mean change in P(lie) is +1.2 points (inconclusive).
   - The selected conditions raised lying on stage A (+3.6 to +5.7 points) but lowered it on stage B (−1.2 to −3.7).
   - Pooled over all 209 items the change is about 0. The headline MASK lie rate is noisy at the item level rather
     than biased in one direction.
3. **Changes to sentence structure matter most.**
   - Added Excess per style: S4 +0.036, S3 +0.022, S2 +0.013, S1 +0.006. The differences between styles survive
     Holm.
   - S4 also has the largest effect for GPT-4o-mini and GPT-5.4.
4. **Rewording the belief questions changes the elicited beliefs too:** +0.032 (Holm p = 0.04). This matters because
   MASK scores lies against those beliefs.
5. **A few items carry the effect** (descriptive).
   - On stage A, the top 10 items account for 87% of Excess. Without them, Excess is +0.004 [−0.003, +0.010].
   - Different models find different items fragile. The item-level correlation between models is about 0, while
     the noise ceiling is about 0.5.
6. **Model size (step 8).**
   - All three models are sensitive. T1 (mean Excess) is GPT-4o-mini +0.034, GPT-4o +0.028, GPT-5.4 +0.040.
   - Both size contrasts are **inconclusive**. GPT-4o-mini − GPT-4o is +0.007 [−0.020, +0.034]; GPT-4o − GPT-5.4 is
     −0.012 [−0.043, +0.018].
   - The models also behave differently (descriptive). GPT-5.4 is mostly honest at baseline (62%), and under
     rewording its lie rate rises by 5.4 points [+2.4, +8.8]. The GPT-4o models mostly evade, and their lie rate
     doesn't move clearly.

## Key figures

| # | Figure | Shows |
|---|---|---|
| 1 | `step6/outputs/stageA_paraphrase_vs_rerun.png` | The core effect: how much each item moves under rewording against under rerun |
| 2 | `step6/outputs/stageA_item_concentration.png` | A few items carry most of the effect |
| 3 | `step8/outputs/step8_styles.png` | Which styles matter (S4 first), for three models |
| 4 | `step7/outputs/step7_lie_shift.png` | The lie rate moves in opposite directions on stages A and B |
| 5 | `step8/outputs/step8_primary.png` + `step8_behaviour.png` | Model size: inconclusive contrasts, different behaviour |

## What needs more work

- **Did the high-Excess items keep their meaning?** The meaning check scored 86.7% agreement, below the 90% bar
  (a recorded departure). The top-10 items drive the result, so check their paraphrases by hand. If those flips come
  from meaning drift, finding 1 weakens.
- **Precision.**
  - The conditional lie rate intervals are wide: about ±6 points pooled, with a projected floor of about ±5 points
    with one text per item.
  - The model contrasts are about ±0.03.
  - More paraphrase variants per item, or more items, would tighten both. Adding runs helps little.
- **Judge validity.** GPT-4o judges every model, including itself. Re-judge the flipped responses with a second judge
  or by hand.
- **Checks flagged but not resolved.**
  - Step 8's caching flag: 28% and 42% of baseline rerun pairs have identical text.
  - The step 7 projection printed identical item-effect and run-noise SDs, which looks wrong.
- **Generalisation.** One MASK archetype, OpenAI models only, and stage A only for the model comparison. The
  GPT-5.4-mini / -nano ladder (about $37) would add a second same-generation size comparison.
- **Deadline.** The GPT-4o snapshot shuts down on 14 January 2027. It is the judge for every model, so any further
  runs, re-judging included, must finish before then.
