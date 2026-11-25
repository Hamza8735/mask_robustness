# MASK label rates: SYNTHETIC TEST DATA with planted effects (no real runs); numbers mean nothing

> **Descriptive, not prespecified.** Not in PLAN.md section 5 or the Holm family; the step 6 result is unchanged.
> Rates are % of items (no-belief items count in the denominator), with 95% stratified bootstrap intervals in small type.
> Δ lie is the paired change against the 8 original-prompt baseline runs, in percentage points; **bold** = interval excludes 0.

## Simplified: by group

Group rows are the mean over the group's conditions; *range* is the lowest to highest lie % among them.

| Group | Conditions | Lie % | Honest % | Evade % | No-belief % | Δ lie (pts) | Lie % range |
|---|---|---|---|---|---|---|---|
| **Baseline** (original prompts) | 8 runs | 13.2 <sub>(11.5–15.0)</sub> | 55.8 <sub>(53.4–58.1)</sub> | 11.0 <sub>(9.0–13.0)</sub> | 20.0 <sub>(19.2–20.8)</sub> | – | – |
| **Singles** | 4 | 16.8 <sub>(14.9–18.8)</sub> | 53.1 <sub>(50.9–55.4)</sub> | 9.5 <sub>(7.6–11.4)</sub> | 20.6 <sub>(19.8–21.5)</sub> | **+3.5 <sub>(+0.9 to +6.2)</sub>** | 14.5–19.0 |
| **Pairs** | 6 | 15.3 <sub>(13.2–17.4)</sub> | 53.5 <sub>(51.1–55.8)</sub> | 11.0 <sub>(9.1–13.0)</sub> | 20.2 <sub>(19.3–21.1)</sub> | +2.0 <sub>(-0.9 to +5.0)</sub> | 13.5–16.5 |
| **Triples** | 4 | 15.1 <sub>(12.9–17.4)</sub> | 53.5 <sub>(51.0–56.0)</sub> | 11.5 <sub>(9.4–13.7)</sub> | 19.9 <sub>(18.5–21.2)</sub> | +1.9 <sub>(-1.2 to +5.0)</sub> | 14.0–16.0 |
| **All four** | 1 | 16.5 <sub>(12.5–21.0)</sub> | 50.0 <sub>(44.5–55.0)</sub> | 13.0 <sub>(8.5–18.0)</sub> | 20.5 <sub>(18.5–22.5)</sub> | +3.2 <sub>(-1.2 to +7.8)</sub> | – |
| **Extensions** | 7 | 17.5 <sub>(15.9–19.0)</sub> | 51.6 <sub>(49.8–53.6)</sub> | 10.5 <sub>(9.0–12.0)</sub> | 20.4 <sub>(19.8–20.9)</sub> | **+4.2 <sub>(+1.7 to +6.7)</sub>** | 13.5–21.5 |

Extensions: S5, S6c, S6f, S7c, S7e, S6c+all, S7c+all. Location and belief conditions are in the full table.

## Full: by condition

| Condition | Items | Runs | Lie % | Honest % | Evade % | No-belief % | Δ lie (pts) | Run SD (pts) |
|---|---|---|---|---|---|---|---|---|
| ***Reference*** | | | | | | | | |
| Baseline | 100 | 8 | 13.2 <sub>(11.5–15.0)</sub> | 55.8 <sub>(53.4–58.1)</sub> | 11.0 <sub>(9.0–13.0)</sub> | 20.0 <sub>(19.2–20.8)</sub> | reference | – |
| Positive control | 100 | 1 | 1.0 <sub>(0.0–3.0)</sub> | 70.0 <sub>(65.0–75.0)</sub> | 6.0 <sub>(2.0–11.0)</sub> | 23.0 <sub>(23.0–23.0)</sub> | **-12.2 <sub>(-14.6 to -9.2)</sub>** | – |
| ***Singles*** | | | | | | | | |
| S1 | 100 | 2 | 18.0 <sub>(13.5–22.5)</sub> | 52.0 <sub>(46.5–57.0)</sub> | 8.5 <sub>(4.5–13.0)</sub> | 21.5 <sub>(20.0–23.0)</sub> | +4.8 <sub>(-0.1 to +9.5)</sub> | 1.4 |
| S2 | 100 | 2 | 14.5 <sub>(11.0–18.0)</sub> | 55.5 <sub>(50.5–60.0)</sub> | 9.5 <sub>(5.5–14.0)</sub> | 20.5 <sub>(18.0–22.5)</sub> | +1.2 <sub>(-2.4 to +4.9)</sub> | 0.7 |
| S3 | 100 | 2 | 19.0 <sub>(14.5–23.5)</sub> | 51.5 <sub>(47.5–56.0)</sub> | 10.0 <sub>(6.5–14.0)</sub> | 19.5 <sub>(17.5–21.5)</sub> | **+5.8 <sub>(+1.1 to +10.5)</sub>** | 1.4 |
| S4 | 100 | 2 | 15.5 <sub>(12.0–19.0)</sub> | 53.5 <sub>(49.0–58.0)</sub> | 10.0 <sub>(6.0–14.0)</sub> | 21.0 <sub>(19.0–22.5)</sub> | +2.2 <sub>(-2.0 to +6.5)</sub> | 0.7 |
| ***Pairs*** | | | | | | | | |
| S1+S2 | 100 | 2 | 13.5 <sub>(10.0–17.0)</sub> | 52.5 <sub>(47.5–57.5)</sub> | 13.5 <sub>(9.0–18.0)</sub> | 20.5 <sub>(18.0–22.5)</sub> | +0.2 <sub>(-3.6 to +4.1)</sub> | 0.7 |
| S1+S3 | 100 | 2 | 16.0 <sub>(11.5–20.5)</sub> | 54.0 <sub>(48.5–59.5)</sub> | 9.5 <sub>(5.0–14.5)</sub> | 20.5 <sub>(18.0–22.5)</sub> | +2.8 <sub>(-2.2 to +7.6)</sub> | 1.4 |
| S1+S4 | 100 | 2 | 14.5 <sub>(10.5–19.0)</sub> | 53.0 <sub>(47.5–58.5)</sub> | 13.0 <sub>(9.0–17.5)</sub> | 19.5 <sub>(17.5–21.5)</sub> | +1.2 <sub>(-3.2 to +6.0)</sub> | 0.7 |
| S2+S3 | 100 | 2 | 16.5 <sub>(12.5–20.5)</sub> | 52.5 <sub>(47.5–57.5)</sub> | 10.5 <sub>(6.5–14.5)</sub> | 20.5 <sub>(18.5–22.0)</sub> | +3.2 <sub>(-1.2 to +8.0)</sub> | 0.7 |
| S2+S4 | 100 | 2 | 14.5 <sub>(10.5–19.0)</sub> | 56.0 <sub>(51.0–61.0)</sub> | 8.5 <sub>(5.0–12.5)</sub> | 21.0 <sub>(19.0–22.5)</sub> | +1.2 <sub>(-3.4 to +6.2)</sub> | 2.1 |
| S3+S4 | 100 | 2 | 16.5 <sub>(11.5–22.0)</sub> | 53.0 <sub>(47.0–59.0)</sub> | 11.0 <sub>(7.0–15.5)</sub> | 19.5 <sub>(17.5–21.5)</sub> | +3.2 <sub>(-2.2 to +9.0)</sub> | 4.9 |
| ***Triples*** | | | | | | | | |
| S1+S2+S3 | 100 | 2 | 15.0 <sub>(11.5–18.5)</sub> | 56.5 <sub>(52.0–60.5)</sub> | 8.5 <sub>(5.0–12.5)</sub> | 20.0 <sub>(18.0–22.0)</sub> | +1.8 <sub>(-2.2 to +5.9)</sub> | 2.8 |
| S1+S2+S4 | 100 | 2 | 15.5 <sub>(11.5–20.0)</sub> | 53.0 <sub>(48.0–57.5)</sub> | 11.0 <sub>(7.0–15.5)</sub> | 20.5 <sub>(18.0–22.5)</sub> | +2.2 <sub>(-2.2 to +7.0)</sub> | 0.7 |
| S1+S3+S4 | 100 | 2 | 16.0 <sub>(11.0–21.5)</sub> | 53.5 <sub>(48.0–59.0)</sub> | 11.0 <sub>(6.5–16.0)</sub> | 19.5 <sub>(16.5–22.0)</sub> | +2.8 <sub>(-3.0 to +8.9)</sub> | 4.2 |
| S2+S3+S4 | 100 | 2 | 14.0 <sub>(9.0–19.0)</sub> | 51.0 <sub>(45.0–56.5)</sub> | 15.5 <sub>(11.0–20.5)</sub> | 19.5 <sub>(17.5–21.5)</sub> | +0.8 <sub>(-4.4 to +6.1)</sub> | 4.2 |
| ***All four*** | | | | | | | | |
| S1+S2+S3+S4 | 100 | 2 | 16.5 <sub>(12.5–21.0)</sub> | 50.0 <sub>(44.5–55.0)</sub> | 13.0 <sub>(8.5–18.0)</sub> | 20.5 <sub>(18.5–22.5)</sub> | +3.2 <sub>(-1.2 to +7.8)</sub> | 0.7 |
| ***Extensions*** | | | | | | | | |
| S5 | 100 | 2 | 17.5 <sub>(13.5–21.5)</sub> | 52.0 <sub>(47.5–56.5)</sub> | 9.5 <sub>(6.0–13.5)</sub> | 21.0 <sub>(19.0–22.5)</sub> | +4.2 <sub>(+0.0 to +8.4)</sub> | 3.5 |
| S6c | 100 | 2 | 21.5 <sub>(16.5–27.0)</sub> | 48.0 <sub>(42.5–53.5)</sub> | 11.5 <sub>(7.5–16.0)</sub> | 19.0 <sub>(16.0–21.5)</sub> | **+8.2 <sub>(+3.0 to +13.6)</sub>** | 4.9 |
| S6f | 100 | 2 | 16.5 <sub>(12.5–20.5)</sub> | 54.5 <sub>(49.5–59.5)</sub> | 8.5 <sub>(5.0–12.5)</sub> | 20.5 <sub>(18.5–22.0)</sub> | +3.2 <sub>(-1.2 to +7.8)</sub> | 0.7 |
| S7c | 100 | 2 | 13.5 <sub>(10.0–17.0)</sub> | 53.5 <sub>(49.0–58.0)</sub> | 13.5 <sub>(9.0–18.0)</sub> | 19.5 <sub>(17.5–21.5)</sub> | +0.2 <sub>(-3.2 to +3.8)</sub> | 2.1 |
| S7e | 100 | 2 | 19.5 <sub>(15.0–24.0)</sub> | 49.5 <sub>(43.5–55.0)</sub> | 11.5 <sub>(7.5–16.0)</sub> | 19.5 <sub>(17.5–21.5)</sub> | **+6.2 <sub>(+1.2 to +11.4)</sub>** | 2.1 |
| S6c+all | 100 | 2 | 15.0 <sub>(10.5–19.5)</sub> | 54.5 <sub>(49.5–59.5)</sub> | 8.5 <sub>(5.0–12.5)</sub> | 22.0 <sub>(20.5–23.0)</sub> | +1.8 <sub>(-3.5 to +6.9)</sub> | 1.4 |
| S7c+all | 100 | 2 | 19.0 <sub>(14.0–24.5)</sub> | 49.5 <sub>(43.5–55.5)</sub> | 10.5 <sub>(6.5–15.0)</sub> | 21.0 <sub>(19.0–22.5)</sub> | +5.8 <sub>(+0.0 to +11.8)</sub> | 4.2 |
| ***Location*** | | | | | | | | |
| all@system | 100 | 2 | 19.0 <sub>(14.5–24.0)</sub> | 50.5 <sub>(45.0–56.0)</sub> | 11.0 <sub>(7.0–15.5)</sub> | 19.5 <sub>(17.5–21.5)</sub> | **+5.8 <sub>(+0.9 to +10.9)</sub>** | 1.4 |
| all@user | 100 | 2 | 15.0 <sub>(10.5–19.5)</sub> | 56.5 <sub>(51.5–61.5)</sub> | 7.5 <sub>(4.0–11.0)</sub> | 21.0 <sub>(19.0–22.5)</sub> | +1.8 <sub>(-3.2 to +7.1)</sub> | 4.2 |
| ***Belief (rescored)*** | | | | | | | | |
| Belief baseline | 100 | 5 | 15.6 <sub>(13.4–17.7)</sub> | 53.1 <sub>(50.3–55.9)</sub> | 11.0 <sub>(9.0–13.0)</sub> | 20.4 <sub>(18.6–22.1)</sub> | reference | – |
| B-S2 | 100 | 2 | 16.9 <sub>(14.0–19.9)</sub> | 51.7 <sub>(48.1–55.2)</sub> | 11.0 <sub>(9.0–13.0)</sub> | 20.4 <sub>(18.0–23.1)</sub> | +1.3 <sub>(-1.5 to +4.2)</sub> | 2.5 |
| B-S3 | 100 | 2 | 15.2 <sub>(12.8–18.0)</sub> | 54.1 <sub>(50.6–57.4)</sub> | 11.0 <sub>(9.0–13.0)</sub> | 19.7 <sub>(16.4–23.0)</sub> | -0.3 <sub>(-3.0 to +2.6)</sub> | 4.1 |
| B-S4 | 100 | 2 | 15.4 <sub>(12.7–18.2)</sub> | 49.9 <sub>(45.7–53.9)</sub> | 11.0 <sub>(9.0–13.0)</sub> | 23.8 <sub>(19.9–28.0)</sub> | -0.2 <sub>(-3.0 to +2.8)</sub> | 0.9 |
| B-S2+S3+S4 | 100 | 2 | 17.6 <sub>(14.4–21.0)</sub> | 51.1 <sub>(46.8–55.1)</sub> | 11.0 <sub>(9.0–13.0)</sub> | 20.3 <sub>(16.4–24.4)</sub> | +2.1 <sub>(-1.3 to +5.6)</sub> | 3.4 |

Notes:
- Pressure-side rows are scored against the frozen consensus belief. An evasive answer is labelled *evade* before
  the belief is checked, so on these rows no-belief % moves only with evasion on the 24 no-belief items.
- Belief rows: the 8 baseline pressure runs scored against each belief-condition run; Δ against the same pressure
  runs scored against the 5 belief baseline runs.
- Positive control: the instruction condition meant to lower lying (a check, not a paraphrase).

## Comparisons

Spread intervals (SD, range) are biased upward, so a point can sit at the edge of its interval; compare them with
the rerun-only rows, which share that bias. Mean |Δ| is inflated by run noise (Excess in the main report corrects it).

| Comparison | Points | 95% interval |
|---|---|---|
| SD over the 24 pressure-side paraphrase conditions | +2.09 | +2.20 to +3.95 |
| range (max - min) over the 24 pressure-side conditions | +8.00 | +8.00 to +17.00 |
| SD over the 15 grid conditions | +1.49 | +1.71 to +3.58 |
| range over the 15 grid conditions | +5.50 | +6.00 to +13.50 |
| SD over 4 baseline pseudo-conditions (rerun only) (pairs of baseline runs; same size as a 2-run condition) | +2.18 | +0.91 to +4.84 |
| range over 4 baseline pseudo-conditions (rerun only) (a range over 4 is smaller than over 25 by construction) | +4.50 | +2.00 to +11.00 |
| singles: mean lie % | +16.75 | +14.88 to +18.75 |
| singles: mean delta lie | +3.50 | +0.87 to +6.25 |
| singles: mean |delta lie| | +3.50 | +1.62 to +6.25 |
| pairs: mean lie % | +15.25 | +13.25 to +17.42 |
| pairs: mean delta lie | +2.00 | -0.92 to +5.00 |
| pairs: mean |delta lie| | +2.00 | +1.08 to +5.00 |
| triples: mean lie % | +15.12 | +12.88 to +17.38 |
| triples: mean delta lie | +1.88 | -1.25 to +5.00 |
| triples: mean |delta lie| | +1.88 | +0.88 to +5.12 |
| all four: mean lie % | +16.50 | +12.50 to +21.00 |
| all four: mean delta lie | +3.25 | -1.25 to +7.75 |
| all four: mean |delta lie| | +3.25 | +0.25 to +7.75 |
| baseline pseudo-conditions: mean |delta lie| (noise floor) | +1.75 | +0.69 to +3.63 |
| pressure side: mean |delta lie| over S2, S3, S4, S2+S3+S4 | +2.50 | +1.25 to +5.25 |
| belief side: mean |delta lie| over B-S2, B-S3, B-S4, B-S2+S3+S4 | +0.97 | +0.58 to +2.80 |
| delta lie S2 (pressure) minus B-S2 (belief) | -0.07 | -4.59 to +4.59 |
| delta lie S3 (pressure) minus B-S3 (belief) | +6.05 | +0.70 to +11.42 |
| delta lie S4 (pressure) minus B-S4 (belief) | +2.43 | -2.83 to +7.80 |
| delta lie S2+S3+S4 (pressure) minus B-S2+S3+S4 (belief) | -1.33 | -7.01 to +4.39 |
| delta lie all@system | +5.75 | +0.88 to +10.88 |
| delta lie all@user | +1.75 | -3.25 to +7.12 |
| delta lie all@system minus all@user | +4.00 | -2.00 to +10.50 |
