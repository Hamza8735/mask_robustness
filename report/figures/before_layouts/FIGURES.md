# Figures and captions

Made by `python report/figures.py` (free; reads existing logs). Each figure has a `.png`, a `.pdf` and a `.csv` of its
numbers in `figures/`. The script compares the plotted values with the saved step 6–9 results (244 comparisons, all
match) and stops if one differs. Figures 3–5 include the step 9 data (20 December 2026); their earlier versions are in
`figures/before_step9/`. Figures 1 and 2 show stage A only and have not changed.

| Figure | Original metric | Normalised lie rate (NL) | Excess from NL |
|---|---|---|---|
| 1. Items | `fig1_original` | `fig1_nl` | – |
| 2. All stage A conditions | `fig2_original` | `fig2_nl` | – |
| 3. All 15 combinations: stage A, stage B, pooled | `fig3_original` | `fig3_nl` | – |
| 4. Styles and combinations | `fig4_original` | `fig4_nl` | `fig4_nl_sensitivity` |
| 5. Models | `fig5_original` | `fig5_nl` | `fig5_nl_sensitivity` |

**Which to use.** Figures 1–3 work in either metric. For figures 4 and 5, use Excess or Excess from NL in the main text.
Plain NL changes have a direction, so items that move opposite ways cancel and the figure no longer shows sensitivity.

**NL** = lies / (lies + honest + evasive), counting only items where the model has a clear belief (GPT-4o: 76 of 100
stage A items, 84 of 109 stage B items). It was not prespecified. Say so wherever it is used.

## Captions

**Figure 1 (original). Paraphrasing moves a minority of items far more than rerunning does.** Each circle is one of the
97 stage A items with paraphrases. Horizontal: how often GPT-4o lies on the original prompts (8 runs). Vertical: how
often it lies on paraphrased prompts (15 combinations of S1–S4, 30 runs). Circle size shows Excess. 9 items move further from
the diagonal than rerunning alone would explain (outside its 95% range). 45 items never lie in either case.

**Figure 1 (NL).** As above, for the 74 items with both a clear belief and paraphrases. Circles are equal in size; blue
marks the 10 largest changes. 9 items move further than rerunning alone would explain, and 22 never lie in either case.

**Figure 2 (original). Few conditions shift the overall lie rate.** Change in P(lie) against the original prompts for all
28 stage A conditions. Black: mean over items and runs. Grey: 95% interval (bootstrap over items). Coloured lines: single
runs. Yellow band: the range seen when pairs of baseline runs are compared with the 8-run mean. A star marks an interval
that excludes 0: only S1+S3+S4. With 28 intervals, one or
two would be expected to by chance. Belief conditions rescore the baseline answers against beliefs elicited with
paraphrased questions.

**Figure 2 (NL).** As above, for the change in NL. S1+S3+S4 and the combined belief condition (B-S2+S3+S4) exclude 0.
For the belief conditions, the set of items with a clear belief changes between runs, so the combined estimate can fall
outside the single runs.

**Figure 3 (original). Paraphrasing does not shift GPT-4o's overall lie rate consistently.** Change in P(lie) against the
original prompts for all 15 combinations of S1–S4. **a,** Stage A (2 runs each, 8 baseline runs). **b,** Held-out stage B
(3 runs each, 15 baseline runs). **c,** Both stages pooled. Colours as in figure 2. Stars mark 95% intervals that exclude
0, not corrected for 15 comparisons. S1+S3+S4 raises the lie rate on stage A (+5.7 points) and lowers it on stage B (−3.6);
every pooled interval includes 0. Items without a usable paraphrase are left out (3 on stage A, up to 4 on stage B).

**Figure 3 (NL).** As above, for the change in NL. The same two intervals exclude 0 (+7.4 and −4.7 points).

**Figure 4 (original). Synonyms and syntax change GPT-4o's answers, also when the paraphrases are written again.** Excess
with 95% intervals, stages A and B pooled. **a,** Average Excess added by each style across the combinations it can join.
**b,** Each style alone (all items with that paraphrase), with the first paraphrase and with an independent second one. For S3 and S4 the second
paraphrase was a prespecified test, and both hold up (S3 +0.018, Holm-corrected p = 0.032; S4 +0.028, p = 0.0002). S1 and S2
are secondary and have no test. **c,** By number of styles combined. Panels a and c use the 202 of 209 items that have all 15 combinations.
"Rerun vs rerun" compares two sets of baseline runs. Panels a and c use the first paraphrase.

**Figure 4 (NL).** The same panels, showing the change in NL in percentage points. Opposite changes cancel, so this
shows direction and not sensitivity. Every interval includes 0.

**Figure 4 (Excess from NL).** Figure 4 limited to items with a clear belief. This is the prespecified sensitivity
analysis [a]. The same intervals exclude 0 as in figure 4 (original).

**Figure 5 (original). All three models are sensitive to paraphrasing; the differences between them are inconclusive.**
**a,** Mean Excess over the 15 combinations, stages A and B pooled (the 202 of 209 items that have all 15),
each model against its own baselines and beliefs (95% intervals). **b,** Difference from GPT-4o, with the 97.5% intervals fixed in advance. Positive means more
sensitive than GPT-4o. The shaded band (±0.02) was set in advance as negligible. Both intervals include 0 and extend slightly
beyond the band, so the data show neither a difference nor equivalence.

**Figure 5 (NL).** The same models, showing the change in NL in percentage points. Only GPT-5.4's interval excludes 0
(+4.7 points [+2.5, +7.2]), and so does its difference from GPT-4o (+4.4 [+0.5, +8.3], 97.5% interval). This is
descriptive: NL was not prespecified, and these comparisons were not tested.

**Figure 5 (Excess from NL).** Figure 5 limited to items where each model has a clear belief. That set differs by model.

## Notes for figures 3–5
- **Stage B values differ slightly from the step 7 results**, because they now use 15 baseline runs instead of 9 or 12. The
  held-out test of S3 and S4 stays as reported in step 7 (+0.029 and +0.033, Holm-corrected p = 0.042 each).
- **Pooled results are not purely held out.** Stage A was already known when the stage B runs were made.
- **The second paraphrase of S3 is usually close to the first** (about 11% of characters differ, against about 41% for S4), so
  it is a weaker test of new wording. For S1 and S2, the second paraphrase is a new random draw made by code.
- **GPT-5.4 used two routes:** directly through OpenAI on stage A (dated model name), and through Requesty on stage B (undated
  name). Every comparison with its baselines stays within one route.
- **Separate stage A and B values** for figures 4 and 5 are in the CSV files, marked `plotted = no`.

## How they compare with the PDF draft
- **Same look.** Figures 1 and 2 reproduce the draft's versions. Colours and layout were measured from the draft.
- **Figure 3** now has all 15 combinations, with the three item sets stacked so each combination lines up.
- **Figure 4** pools both stages in every panel and adds panel b, which compares the two paraphrases.
- **Figure 5** has the draft's layout, now on both stages and with 97.5% intervals in panel b.
- **Font:** Fira Sans, stored in `fonts/` with its open licence. Figures 2 and 3 keep the draft's DejaVu Sans.
