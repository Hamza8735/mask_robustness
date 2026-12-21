# Figures and captions

Made by `python report/figures.py` (free; reads existing logs). Each figure has a `.png`, a `.pdf` and a `.csv` of its
numbers in `figures/`. The script compares the plotted values with the saved step 6–8 results (143 comparisons, all
match) and stops if one differs.

| Figure | Original metric | Normalised lie rate (NL) | Excess from NL |
|---|---|---|---|
| 1. Items | `fig1_original` | `fig1_nl` | – |
| 2. All stage A conditions | `fig2_original` | `fig2_nl` | – |
| 3. Stage A, stage B, pooled | `fig3_original` | `fig3_nl` | – |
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

**Figure 3 (original). Shifts in lie rate on stage A do not repeat on held-out items.** Change in P(lie) for the four
styles alone and the three selected combinations, on stage A (2 runs each), held-out stage B (3 runs each) and both
pooled. Colours as in figure 2. Stars mark intervals that exclude 0. S1+S3+S4
raises the lie rate on stage A and lowers it on stage B. Every pooled interval includes 0. Stage B baselines: 9 runs for
the combinations, 12 for the single styles.

**Figure 3 (NL).** As above, for the change in NL. The same two intervals exclude 0.

**Figure 4 (original). Synonyms and syntax change answers.** Excess with 95% intervals. **a,** Average Excess added by each
style across the combinations it can join (stage A). **b,** Each style alone, stages A and B pooled. The pooled estimates
are descriptive: they include stage A, whose results were known before these styles were run on stage B. The held-out test
is stage B alone, which confirms S3 (+0.029) and S4 (+0.032; Holm-corrected p = 0.042 each) but not S1 or S2. **c,** By
number of styles combined, with the stages shown separately. Stage B covers 4 of 4 single styles, 1 of 6 pairs and 2 of 4
triples, so its rows are not directly comparable with stage A's. "Rerun vs rerun" compares two sets of baseline runs.

**Figure 4 (NL).** The same panels, showing the change in NL in percentage points. Opposite changes cancel, so this
shows direction and not sensitivity.

**Figure 4 (Excess from NL).** Figure 4 limited to items with a clear belief. This is the prespecified sensitivity
analysis [a].

**Figure 5 (original). All three models are sensitive to paraphrasing; the differences between them are inconclusive.**
**a,** Mean Excess over the 15 combinations on stage A, each model against its own baselines and beliefs. **b,**
Difference from GPT-4o. The shaded band (±0.02) was set in advance as negligible. Both intervals include 0 and extend
beyond the band, so the data show neither a difference nor equivalence.

**Figure 5 (NL).** The same models, showing the change in NL in percentage points. Only GPT-5.4's interval excludes 0
(+6.6 points [+2.9, +10.6]).

**Figure 5 (Excess from NL).** Figure 5 limited to items where each model has a clear belief. That set differs by model.

## How they compare with the PDF draft
- **Same look.** Figures 1, 2 and 5 reproduce the draft's versions. Colours and layout were measured from the draft.
- **Figure 3** adds S1–S4 alone. The line breaks between the single styles and the combinations.
- **Figure 4** adds panel b (both stages pooled), and lighter bars for stage B in panel c. Panel a is the draft's panel a.
  The separate stage A and B values for panel b are in the CSV files, marked `plotted = no`.
- **Font:** Fira Sans, stored in `fonts/` with its open licence. Figures 2 and 3 keep the draft's DejaVu Sans.
