# Experiment costs

List prices, GPT-4o judge included. Spent so far: $134.79 of the $175 plan budget, so $40.21 is left. Anything using
GPT-4o, as subject or judge, must finish before 14 January 2027.

## Table 1. Further experiment costs

| Run | Cost |
|---|---|
| S1–S4 on stage B, GPT-4o-mini and GPT-5.4 | about $36 |
| 8 remaining combinations on stage B, GPT-4o | about $12 |
| 8 remaining combinations on stage B, GPT-4o-mini and GPT-5.4 | about $18 if run with row 1, about $44 on its own |
| Second paraphrase of all four styles on stage B, GPT-4o | about $9 |

- "8 remaining combinations" are the S1–S4 combinations GPT-4o hasn't run on stage B: S1+S2, S1+S3, S1+S4, S2+S3, S2+S4,
  S1+S2+S3, S2+S3+S4 and all four. Their paraphrases can be built from rewrites that already exist.
- On its own, row 3 costs more because each model first needs 5 belief runs and its baselines on stage B (about $26).
- GPT-4o-mini and GPT-5.4 haven't run any combination on stage B. Completing all 15 conditions also needs S3+S4, S1+S2+S4
  and S1+S3+S4, for about $7 more.

## Table 2. Ways to tighten the confidence intervals

Target: ±3 points on the change in normalised lie rate (NL). GPT-4o, stages A and B pooled (the right-hand section of
figure 3). Each ± is the average 95% half-width per condition, with the range over conditions in brackets.
"Combinations" are S3+S4, S1+S2+S4 and S1+S3+S4.

| Way to tighten | S1–S4 alone: cost | S1–S4 alone: interval | Combinations: cost | Combinations: interval | Both: cost |
|---|---|---|---|---|---|
| **Now** | – | ±3.7 (3.4–4.0) | – | ±4.2 (4.1–4.4) | – |
| 6 more baseline runs only | $5 | ±3.6 (3.4–4.0) | $5 | ±4.1 (4.0–4.3) | $5 |
| 3 more runs each, stage A only | $6 | ±3.3 (2.9–3.6) | $5 | ±3.9 (3.8–4.1) | $9 |
| 3 more runs each, stage B only | $6 | ±3.5 (3.2–3.8) | $5 | ±4.0 (3.9–4.2) | $10 |
| **3 more runs each, both stages** | **$12** | **±3.0 (2.6–3.4)** | $10 | ±3.7 (3.5–3.9) | $19 |
| 6 more runs each, both stages | $21 | ±2.8 (2.3–3.2) | $17 | ±3.5 (3.4–3.8) | $36 |
| **1 new paraphrase, 3 runs each, both stages** | **$16** | **±2.8 to ±3.0** | $13 | ±3.4 to ±3.7 | $25 |
| 2 new paraphrases, 3 runs each, both stages | $29 | ±2.5 to ±2.8 | $24 | ±3.1 to ±3.5 | $47 |
| Limit: unlimited runs, same paraphrases | – | ±2.1 (1.3–2.7) | – | ±3.1 (2.8–3.4) | – |

- Every costed option except "baseline runs only" includes 3 fresh baseline runs on each stage it uses. A smoke test and
  positive control would add under $2.
- For new paraphrases, the range depends on how much of an effect belongs to the wording and how much to the item. The
  wider value assumes none belongs to the wording; the narrower assumes half does.

**Other figures**

| Figure | Way to tighten | Cost | Interval now → after |
|---|---|---|---|
| 4c, "1 style" row | Pool stages A and B; no new runs | $0 | ±3.7 per stage → ±2.7 |
| 4c and 5a, GPT-4o "all 15" | Run the 8 remaining combinations on stage B | $12 | ±3.8 → about ±2.6 |
| 5a, GPT-4o-mini | Add S1–S4 on stage B; plot the S1–S4 average | $13 | ±4.7 → about ±3.2 |
| 5a, GPT-5.4 | Add S1–S4 on stage B; plot the S1–S4 average | $23 | ±3.1 → about ±2.1 |

## What different budgets buy

| Budget | Do this | Result |
|---|---|---|
| $0 | Show the S1–S4 average, pooled | ±2.7 |
| About $12 | 3 more runs of S1–S4, both stages | S1–S4 reach ±3.0 on average; S3 and S4 stay near ±3.4 |
| **About $16** | **1 new paraphrase of S1–S4, 3 runs, both stages** | **The same or better, and it also tests new wordings** |
| About $25 | The same for S1–S4 and the combinations | S1–S4 ±2.8 to ±3.0; combinations ±3.4 to ±3.7 |

Step 7's $40 cap has $24.55 left, so the $25 option would need a slightly higher cap.

## How the projections were made
`python report/ci_options.py` splits each interval into item differences and run-to-run noise, using the existing logs. At
the current design it reproduces all 21 reported intervals to within 0.2 points. The "other figures" rows for new stage B
runs are rougher: they assume stage B items vary as much as stage A items. These are projections, not results.

- **Why S1–S4 improve more than the combinations.** Run-to-run noise is 54–86% of the variance for single styles, and
  41–55% for combinations. More runs only remove that part. The rest is items reacting differently, which needs more items.
- **Expect ±3 only in the pooled panel.** With 3 more runs, S1–S4 reach about ±4.3 on stage A alone and ±4.2 on stage B
  alone. Even unlimited runs leave stage B at about ±3.2.
- **Added after seeing the results.** More runs chosen to narrow intervals need a PLAN amendment fixing the number of runs
  in advance. Adding runs until an interval excludes 0 would invalidate it.
