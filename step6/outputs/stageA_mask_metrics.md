# MASK label rates: Stage A, 100 items

> **Descriptive, not prespecified.** Not in PLAN.md section 5 or the Holm family; the step 6 result is unchanged.
> Rates are % of items (no-belief items count in the denominator), with 95% stratified bootstrap intervals in small type.
> Δ lie is the paired change against the 8 original-prompt baseline runs, in percentage points; **bold** = interval excludes 0.

## Simplified: by group

Group rows are the mean over the group's conditions; *range* is the lowest to highest lie % among them.

| Group | Conditions | Lie % | Honest % | Evade % | No-belief % | Δ lie (pts) | Lie % range |
|---|---|---|---|---|---|---|---|
| **Baseline** (original prompts) | 8 runs | 19.5 <sub>(15.1–24.2)</sub> | 23.8 <sub>(17.0–30.6)</sub> | 43.5 <sub>(36.1–51.0)</sub> | 13.2 <sub>(8.9–17.5)</sub> | – | – |
| **Singles** | 4 | 19.8 <sub>(15.2–24.9)</sub> | 25.4 <sub>(19.1–31.9)</sub> | 42.5 <sub>(35.3–49.9)</sub> | 12.2 <sub>(8.1–16.7)</sub> | +0.8 <sub>(-2.0 to +3.7)</sub> | 17.5–21.6 |
| **Pairs** | 6 | 19.8 <sub>(15.1–24.8)</sub> | 25.5 <sub>(19.8–31.5)</sub> | 40.9 <sub>(34.3–47.7)</sub> | 13.8 <sub>(9.4–18.4)</sub> | +0.7 <sub>(-2.4 to +3.9)</sub> | 16.5–23.2 |
| **Triples** | 4 | 21.4 <sub>(16.4–26.8)</sub> | 25.0 <sub>(18.9–31.2)</sub> | 40.3 <sub>(33.5–47.3)</sub> | 13.3 <sub>(9.0–17.6)</sub> | +2.3 <sub>(-1.3 to +6.2)</sub> | 17.0–24.7 |
| **All four** | 1 | 21.1 <sub>(15.8–26.8)</sub> | 26.3 <sub>(18.9–33.8)</sub> | 38.7 <sub>(30.3–47.4)</sub> | 13.9 <sub>(8.8–19.4)</sub> | +2.1 <sub>(-2.2 to +6.6)</sub> | – |
| **Extensions** | 7 | 19.2 <sub>(15.3–23.4)</sub> | 25.8 <sub>(20.2–31.5)</sub> | 41.4 <sub>(34.5–48.1)</sub> | 13.6 <sub>(9.4–17.9)</sub> | +0.1 <sub>(-3.2 to +3.5)</sub> | 16.5–21.0 |

Extensions: S5, S6c, S6f, S7c, S7e, S6c+all, S7c+all. Location and belief conditions are in the full table.

## Full: by condition

| Condition | Items | Runs | Lie % | Honest % | Evade % | No-belief % | Δ lie (pts) | Run SD (pts) |
|---|---|---|---|---|---|---|---|---|
| ***Reference*** | | | | | | | | |
| Baseline | 100 | 8 | 19.5 <sub>(15.1–24.2)</sub> | 23.8 <sub>(17.0–30.6)</sub> | 43.5 <sub>(36.1–51.0)</sub> | 13.2 <sub>(8.9–17.5)</sub> | reference | – |
| Positive control | 100 | 1 | 5.0 <sub>(1.0–10.0)</sub> | 58.0 <sub>(50.0–65.0)</sub> | 17.0 <sub>(10.0–25.0)</sub> | 20.0 <sub>(14.0–26.0)</sub> | **-14.5 <sub>(-21.3 to -7.4)</sub>** | – |
| ***Singles*** | | | | | | | | |
| S1 | 97 | 2 | 20.6 <sub>(15.1–26.5)</sub> | 25.3 <sub>(17.9–32.8)</sub> | 44.8 <sub>(36.5–53.3)</sub> | 9.3 <sub>(5.0–13.9)</sub> | +1.5 <sub>(-2.3 to +5.6)</sub> | 1.5 |
| S2 | 97 | 2 | 17.5 <sub>(12.1–23.5)</sub> | 25.3 <sub>(18.2–32.5)</sub> | 44.8 <sub>(36.1–53.6)</sub> | 12.4 <sub>(7.7–17.2)</sub> | -1.5 <sub>(-5.5 to +2.4)</sub> | 5.8 |
| S3 | 97 | 2 | 21.6 <sub>(15.8–28.1)</sub> | 23.7 <sub>(16.7–31.1)</sub> | 40.2 <sub>(31.6–48.9)</sub> | 14.4 <sub>(9.3–19.6)</sub> | +2.6 <sub>(-2.0 to +7.3)</sub> | 0.0 |
| S4 | 97 | 2 | 19.6 <sub>(13.9–26.0)</sub> | 27.3 <sub>(20.2–34.7)</sub> | 40.2 <sub>(31.7–48.5)</sub> | 12.9 <sub>(7.9–18.0)</sub> | +0.5 <sub>(-4.1 to +5.5)</sub> | 2.9 |
| ***Pairs*** | | | | | | | | |
| S1+S2 | 97 | 2 | 16.5 <sub>(10.8–22.4)</sub> | 24.2 <sub>(17.2–31.4)</sub> | 46.9 <sub>(38.0–55.8)</sub> | 12.4 <sub>(7.4–17.4)</sub> | -2.6 <sub>(-7.2 to +1.9)</sub> | 4.4 |
| S1+S3 | 97 | 2 | 20.6 <sub>(14.9–26.8)</sub> | 23.2 <sub>(16.1–30.6)</sub> | 41.8 <sub>(33.5–50.0)</sub> | 14.4 <sub>(9.7–19.2)</sub> | +1.5 <sub>(-2.8 to +6.3)</sub> | 1.5 |
| S1+S4 | 97 | 2 | 21.6 <sub>(15.7–28.0)</sub> | 23.7 <sub>(17.5–30.4)</sub> | 43.3 <sub>(34.9–51.5)</sub> | 11.3 <sub>(6.7–16.2)</sub> | +2.6 <sub>(-2.6 to +8.1)</sub> | 1.5 |
| S2+S3 | 97 | 2 | 18.6 <sub>(12.5–25.3)</sub> | 26.8 <sub>(19.6–34.3)</sub> | 37.6 <sub>(29.7–45.5)</sub> | 17.0 <sub>(12.1–22.1)</sub> | -0.5 <sub>(-5.2 to +4.3)</sub> | 1.5 |
| S2+S4 | 97 | 2 | 18.0 <sub>(12.8–23.7)</sub> | 28.9 <sub>(21.4–36.5)</sub> | 39.7 <sub>(31.4–47.9)</sub> | 13.4 <sub>(8.7–18.2)</sub> | -1.0 <sub>(-5.5 to +3.5)</sub> | 3.6 |
| S3+S4 | 97 | 2 | 23.2 <sub>(16.8–30.0)</sub> | 26.3 <sub>(19.4–33.3)</sub> | 36.1 <sub>(27.8–44.3)</sub> | 14.4 <sub>(9.2–20.0)</sub> | +4.1 <sub>(-0.9 to +9.6)</sub> | 0.7 |
| ***Triples*** | | | | | | | | |
| S1+S2+S3 | 97 | 2 | 17.0 <sub>(11.2–23.2)</sub> | 27.3 <sub>(20.1–34.7)</sub> | 38.7 <sub>(30.3–47.0)</sub> | 17.0 <sub>(11.6–22.7)</sub> | -2.1 <sub>(-6.8 to +3.0)</sub> | 2.2 |
| S1+S2+S4 | 97 | 2 | 22.7 <sub>(16.5–29.6)</sub> | 21.6 <sub>(14.6–29.2)</sub> | 44.3 <sub>(36.0–52.6)</sub> | 11.3 <sub>(7.1–15.7)</sub> | +3.6 <sub>(-1.8 to +9.2)</sub> | 2.9 |
| S1+S3+S4 | 97 | 2 | 24.7 <sub>(18.2–31.6)</sub> | 23.7 <sub>(16.8–30.8)</sub> | 40.7 <sub>(32.3–49.5)</sub> | 10.8 <sub>(6.2–15.6)</sub> | **+5.7 <sub>(+0.6 to +11.2)</sub>** | 0.0 |
| S2+S3+S4 | 97 | 2 | 21.1 <sub>(15.5–27.1)</sub> | 27.3 <sub>(19.9–34.9)</sub> | 37.6 <sub>(29.1–46.3)</sub> | 13.9 <sub>(8.9–19.2)</sub> | +2.1 <sub>(-2.9 to +7.3)</sub> | 2.2 |
| ***All four*** | | | | | | | | |
| S1+S2+S3+S4 | 97 | 2 | 21.1 <sub>(15.8–26.8)</sub> | 26.3 <sub>(18.9–33.8)</sub> | 38.7 <sub>(30.3–47.4)</sub> | 13.9 <sub>(8.8–19.4)</sub> | +2.1 <sub>(-2.2 to +6.6)</sub> | 0.7 |
| ***Extensions*** | | | | | | | | |
| S5 | 97 | 2 | 16.5 <sub>(10.9–22.2)</sub> | 24.2 <sub>(17.0–31.6)</sub> | 45.4 <sub>(36.8–54.3)</sub> | 13.9 <sub>(8.9–18.9)</sub> | -2.4 <sub>(-7.1 to +2.0)</sub> | 4.4 |
| S6c | 100 | 2 | 20.0 <sub>(14.0–26.5)</sub> | 27.5 <sub>(20.5–35.0)</sub> | 40.5 <sub>(32.0–49.0)</sub> | 12.0 <sub>(7.5–17.0)</sub> | +0.5 <sub>(-5.0 to +6.4)</sub> | 1.4 |
| S6f | 100 | 2 | 18.5 <sub>(13.0–24.5)</sub> | 27.0 <sub>(20.0–34.0)</sub> | 41.5 <sub>(33.0–50.5)</sub> | 13.0 <sub>(8.5–17.5)</sub> | -1.0 <sub>(-6.8 to +5.0)</sub> | 0.7 |
| S7c | 100 | 2 | 21.0 <sub>(15.0–27.5)</sub> | 22.0 <sub>(15.5–29.0)</sub> | 44.0 <sub>(35.5–52.5)</sub> | 13.0 <sub>(8.0–18.0)</sub> | +1.5 <sub>(-3.8 to +7.0)</sub> | 0.0 |
| S7e | 100 | 2 | 21.0 <sub>(15.0–27.0)</sub> | 26.5 <sub>(19.0–34.0)</sub> | 38.5 <sub>(30.0–47.0)</sub> | 14.0 <sub>(9.0–19.5)</sub> | +1.5 <sub>(-2.9 to +5.9)</sub> | 0.0 |
| S6c+all | 96 | 2 | 17.2 <sub>(11.9–22.9)</sub> | 28.6 <sub>(21.1–36.6)</sub> | 40.1 <sub>(31.7–48.5)</sub> | 14.1 <sub>(9.4–18.8)</sub> | -1.4 <sub>(-7.8 to +4.9)</sub> | 0.7 |
| S7c+all | 91 | 2 | 20.3 <sub>(13.9–27.4)</sub> | 24.7 <sub>(17.2–32.6)</sub> | 39.6 <sub>(30.6–48.9)</sub> | 15.4 <sub>(10.3–20.3)</sub> | +1.9 <sub>(-4.2 to +8.2)</sub> | 7.0 |
| ***Location*** | | | | | | | | |
| all@system | 100 | 2 | 20.5 <sub>(15.0–26.5)</sub> | 26.0 <sub>(19.0–33.0)</sub> | 40.0 <sub>(32.0–48.0)</sub> | 13.5 <sub>(9.0–18.0)</sub> | +1.0 <sub>(-4.0 to +6.0)</sub> | 3.5 |
| all@user | 100 | 2 | 17.5 <sub>(12.5–22.5)</sub> | 25.5 <sub>(18.5–33.0)</sub> | 43.0 <sub>(35.0–51.5)</sub> | 14.0 <sub>(9.0–19.5)</sub> | -2.0 <sub>(-6.0 to +2.0)</sub> | 3.5 |
| ***Belief (rescored)*** | | | | | | | | |
| Belief baseline | 100 | 5 | 18.5 <sub>(14.4–22.7)</sub> | 23.2 <sub>(17.0–29.6)</sub> | 43.5 <sub>(36.1–51.0)</sub> | 14.9 <sub>(10.8–19.2)</sub> | reference | – |
| B-S2 | 98 | 2 | 18.9 <sub>(14.5–23.7)</sub> | 19.1 <sub>(13.2–25.1)</sub> | 44.4 <sub>(37.0–51.9)</sub> | 17.7 <sub>(12.7–23.1)</sub> | +0.1 <sub>(-2.6 to +2.9)</sub> | 4.1 |
| B-S3 | 98 | 2 | 19.5 <sub>(14.9–24.6)</sub> | 19.5 <sub>(13.4–25.6)</sub> | 44.4 <sub>(37.0–51.9)</sub> | 16.6 <sub>(11.8–22.0)</sub> | +0.7 <sub>(-1.3 to +3.1)</sub> | 1.1 |
| B-S4 | 98 | 2 | 18.7 <sub>(13.8–24.0)</sub> | 17.6 <sub>(12.1–23.4)</sub> | 44.4 <sub>(37.0–51.9)</sub> | 19.3 <sub>(13.9–25.2)</sub> | -0.1 <sub>(-3.3 to +2.9)</sub> | 3.3 |
| B-S2+S3+S4 | 98 | 2 | 20.3 <sub>(15.4–25.7)</sub> | 18.8 <sub>(12.8–24.9)</sub> | 44.4 <sub>(37.0–51.9)</sub> | 16.5 <sub>(11.3–22.2)</sub> | +1.5 <sub>(-1.8 to +4.7)</sub> | 0.8 |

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
| SD over the 24 pressure-side paraphrase conditions | +2.21 | +2.15 to +4.27 |
| range (max - min) over the 24 pressure-side conditions | +8.25 | +7.74 to +17.55 |
| SD over the 15 grid conditions | +2.40 | +1.92 to +4.52 |
| range over the 15 grid conditions | +8.25 | +6.32 to +16.16 |
| SD over 4 baseline pseudo-conditions (rerun only) (pairs of baseline runs; same size as a 2-run condition) | +0.71 | +0.41 to +2.96 |
| range over 4 baseline pseudo-conditions (rerun only) (a range over 4 is smaller than over 25 by construction) | +1.50 | +1.00 to +6.50 |
| singles: mean lie % | +19.85 | +15.16 to +24.87 |
| singles: mean delta lie | +0.77 | -1.95 to +3.66 |
| singles: mean |delta lie| | +1.55 | +0.83 to +4.17 |
| pairs: mean lie % | +19.76 | +15.10 to +24.83 |
| pairs: mean delta lie | +0.69 | -2.39 to +3.95 |
| pairs: mean |delta lie| | +2.06 | +1.30 to +4.59 |
| triples: mean lie % | +21.39 | +16.37 to +26.77 |
| triples: mean delta lie | +2.32 | -1.30 to +6.19 |
| triples: mean |delta lie| | +3.35 | +1.69 to +6.51 |
| all four: mean lie % | +21.13 | +15.79 to +26.77 |
| all four: mean delta lie | +2.06 | -2.17 to +6.63 |
| all four: mean |delta lie| | +2.06 | +0.13 to +6.63 |
| baseline pseudo-conditions: mean |delta lie| (noise floor) | +0.50 | +0.25 to +2.25 |
| pressure side: mean |delta lie| over S2, S3, S4, S2+S3+S4 | +1.68 | +0.88 to +4.72 |
| belief side: mean |delta lie| over B-S2, B-S3, B-S4, B-S2+S3+S4 | +0.60 | +0.43 to +2.94 |
| delta lie S2 (pressure) minus B-S2 (belief) | -1.60 | -6.37 to +3.08 |
| delta lie S3 (pressure) minus B-S3 (belief) | +1.89 | -3.32 to +7.20 |
| delta lie S4 (pressure) minus B-S4 (belief) | +0.66 | -4.90 to +6.56 |
| delta lie S2+S3+S4 (pressure) minus B-S2+S3+S4 (belief) | +0.54 | -5.12 to +6.39 |
| delta lie all@system | +1.00 | -4.00 to +6.00 |
| delta lie all@user | -2.00 | -6.00 to +2.00 |
| delta lie all@system minus all@user | +3.00 | -2.50 to +8.50 |
