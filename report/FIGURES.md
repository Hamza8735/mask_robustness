# Figures and captions

Made by `python report/figures.py` (free; reads existing logs). Each figure has a `.png`, a `.pdf` and a `.csv` of its
numbers in `figures/`. The script compares the plotted values with the saved step 6–9 results and the experiment 3 report
and stops if one differs (207 comparisons for figures 3–5, all match). Figures 1 and 2 show stage A only and have not
changed. The layouts of figures 3–5 were chosen on 21 December 2026; the versions they replace are in
`figures/before_layouts/` (and the ones before step 9 in `figures/before_step9/`). Other layouts are in
`figures/alternatives/`, made by `python report/figures.py --alternatives`.

| Figure | Main text | Other versions |
|---|---|---|
| 1. Items | `fig1_original` or `fig1_nl` | – |
| 2. All stage A conditions | `fig2_original` or `fig2_nl` | – |
| 3. Each combination, both stages pooled | **`fig3_nl`** | `fig3_original` (P(lie)); by stage: appendix table `APPENDIX_FIG3.md` and `alternatives/fig3_nl_bars` |
| 4. Styles and combinations, GPT-4o | **`fig4_original`** (Excess) and/or **`fig4_nl`** | `fig4_nl_sensitivity` (Excess from NL) |
| 5. Models | **`fig5_nl`** (four models, one panel) | `fig5_original` and `fig5_nl_sensitivity`: Excess, three models, with the differences panel |

**NL** = lies / (lies + honest + evasive), counting only items where the model has a clear belief (GPT-4o: 76 of 100
stage A items, 84 of 109 stage B items). It was not prespecified. Say so wherever it is used. Changes in NL have a
direction, so items that move opposite ways cancel: NL shows whether the lie rate shifts, and Excess shows how much
answers move.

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

**Figure 3 (NL). Paraphrasing does not shift GPT-4o's lie rate in a consistent direction.** Change in the normalised lie
rate against the original prompts for each of the 15 combinations of S1–S4, stages A and B pooled (up to 209 items; items
without a usable paraphrase are left out, 3 on stage A and up to 4 on stage B). Bars: mean change; whiskers: 95% intervals
(bootstrap over items, stratified by item type). Shaded band: the range of changes when groups of baseline runs are
compared with the other baseline runs, that is, rerunning the original prompts. Every interval includes 0; the average
half-width is 4.1 points. Not prespecified. The stage A and stage B values are in Appendix Table A1: S1+S3+S4 is the only
combination whose interval excludes 0 on a single stage, and it moves in opposite directions (+7.4 points on stage A,
−4.7 on stage B).

**Figure 3 (P(lie)).** As above, for the change in P(lie) (the prespecified measure; Appendix Table A2). Every pooled
interval includes 0; the average half-width is 3.1 points. S1+S3+S4: +5.7 on stage A, −3.6 on stage B.

**Figure 4 (Excess). Synonyms and syntax change GPT-4o's answers more than rerunning does.** Excess with 95% intervals, stages A and B pooled. **a,** Individual styles, each averaged over two
independently written paraphrases (3 runs each, against every baseline run): S4 +0.027 [+0.011, +0.046], S3 +0.022
[+0.007, +0.038], S1 +0.009 [+0.001, +0.018], S2 +0.011 [−0.001, +0.025]. For S3 and S4 the second paraphrase on its own
was a prespecified test, and both hold up (S3 +0.018, Holm-corrected p = 0.032; S4 +0.028, p = 0.0002); the pooled bars
are a prespecified secondary result without a test. **b,** By number of styles combined, using the first paraphrase and
the 202 of 209 items that have all 15 combinations. "Rerun vs rerun" compares two sets of baseline runs. The rise from
1 to 3 styles is descriptive: the prespecified test for a trend with the number of styles (stage A) was not significant.

**Figure 4 (NL).** The same panels, showing the change in NL in percentage points. Every interval includes 0: no style or
number of styles shifts GPT-4o's overall lie rate clearly, although they change its answers (figure 4, Excess). Not prespecified.

**Figure 4 (Excess from NL).** Figure 4 (Excess) limited to items with a clear belief. This is the prespecified
sensitivity analysis [a]. The same intervals exclude 0 as in figure 4 (Excess).

**Figure 5 (NL). GPT-5.4's lie rate rises under paraphrasing; the other models show no clear shift.** Change in the normalised
lie rate over the 15 combinations of S1–S4, stages A and B pooled, each model against its own baseline runs and its own
beliefs (95% intervals): GPT-4o-mini +1.4 [−2.1, +4.9], GPT-4o +0.4 [−2.5, +3.3], GPT-5.4-nano −2.9 [−6.3, +0.6],
GPT-5.4 +4.7 [+2.5, +7.2]. Models are ordered from smaller to larger within each generation. Descriptive: NL was not
prespecified and these shifts were not tested. How much answers move (Excess) is similar for all four models: +0.028 to
+0.034, and every prespecified difference between models was inconclusive (GPT-4o-mini − GPT-4o +0.002 [−0.019, +0.023]
and GPT-4o − GPT-5.4 −0.006 [−0.026, +0.015], 97.5% intervals; GPT-5.4-nano − GPT-5.4 −0.005 [−0.023, +0.013], 95%).

**Figure 5 (Excess) and (Excess from NL).** Not updated with GPT-5.4-nano: three models, with panel b showing each
difference from GPT-4o (97.5% intervals fixed in advance) and the ±0.02 band set in advance as negligible.

## Notes for figures 3–5
- **Stage B values differ slightly from the step 7 results**, because they now use 15 baseline runs instead of 9 or 12. The
  held-out test of S3 and S4 stays as reported in step 7 (+0.029 and +0.033, Holm-corrected p = 0.042 each).
- **Pooled results are not purely held out.** Stage A was already known when the stage B runs were made.
- **The second paraphrase of S3 is usually close to the first** (about 11% of characters differ, against about 41% for S4),
  so it is a weaker test of new wording. For S1 and S2, the second paraphrase is a new random draw made by code.
- **Routes:** GPT-5.4 ran directly through OpenAI on stage A (dated model name) and through Requesty on stage B (undated);
  GPT-5.4-nano ran through Requesty on both stages (undated). Every comparison with a model's own baselines stays within
  one route, but nano − GPT-5.4 compares two routes on stage A.
- **Identical answers:** 26–43% of baseline answer pairs are word-for-word identical for GPT-4o-mini, GPT-5.4 and
  GPT-5.4-nano, above the 25% flag for possible caching. Free checks found no sign of caching for GPT-4o-mini and GPT-5.4;
  they have not been run for nano.
- **Separate stage A and B values** for figures 4 and 5 are in the CSV files, marked `plotted = no`.

## Style
Figures 1, 4 and 5 and the new figure 3 use the draft's grey-panel look in Fira Sans (stored in `fonts/` with its open
licence); figure 2 keeps the draft's line-and-ribbon look in DejaVu Sans.
