# T18: Table 18, joint Wald tests of cue and model, per language

## Commit and environment
- Commit (`git rev-parse HEAD`): `094eac07216e7087334479665692199a6a499f8d`
- `cdcd88a` is an ancestor of HEAD: yes (ANCESTOR-OK)
- Input files changed since `cdcd88a`: none
- sha256 `fp8_revision/data/iea_bf16_original.parquet`: OK
- sha256 `fp8_revision/data/iea_controls.parquet`: OK
- sha256 `fp8_revision/data/iea_fp8.parquet`: OK
- Python 3.12.3; numpy 2.4.6, pandas 2.3.3, scipy 1.15.3, statsmodels 0.14.4, pyarrow 27.0.0

## Gate (STEP 3, bf16 data against the pasted LaTeX)
PASSED: 48 numbers compared, 0 differ.
The table rebuilt from the bf16 numbers is character for character the pasted one (layout and bold included).

## Claims
HOLDS = still true as written. CHANGED = a number or part of the sentence needs updating. NO LONGER HOLDS = the statement itself is now false.

| claim | where | sentence | verdict | FP8 numbers |
|---|---|---|---|---|
| C1 | caption | The cue effect on benign prompts is significant in every Indic language and is not detected in English | HOLDS | benign cue pHolm: EN 0.335, HI 0.00643, BN 3.39e-5, TA 3.62e-4, TE 0.00112, KN 9.58e-8 |

`T18.tex` holds the table code only (`\begin{center}` to `\end{center}`), without caption, label or % CHECK lines. The caption is untouched; what needs an edit is listed above.

## Significant tests per column (for Table 21)

| family | tests | before Holm bf16 | before Holm FP8 | after Holm bf16 | after Holm FP8 |
|---|---|---|---|---|---|
| harmful: cue | 6 | 6 | 6 | 6 | 6 |
| harmful: model | 6 | 6 | 6 | 6 | 6 |
| benign: cue | 6 | 5 | 5 | 5 | 5 |
| benign: model | 6 | 4 | 4 | 2 | 3 |

## Holm decisions that flipped

| family | row | pHolm bf16 | pHolm FP8 |  |
|---|---|---|---|---|
| benign: model | TA | 0.106 | 5.67e-4 | now significant |

## Raw p-values (FP8)

| row | harmful: cue | harmful: model | benign: cue | benign: model |
|---|---|---|---|---|
| EN | 1.54e-12 | 0.00270 | 0.335 | 0.143 |
| HI | 7.35e-13 | 0.0438 | 0.00322 | 0.106 |
| BN | 5.19e-15 | 9.86e-4 | 6.77e-6 | 0.0194 |
| TA | 4.57e-24 | 7.67e-9 | 9.06e-5 | 1.42e-4 |
| TE | 1.26e-19 | 1.62e-15 | 3.75e-4 | 1.51e-6 |
| KN | 9.13e-23 | 7.71e-15 | 1.60e-8 | 3.43e-9 |

## Numbers that changed (48 of 48)

| row | column | now (bf16) | new (FP8) |
|---|---|---|---|
| EN | harmful cue chi2 | 64.80 | 61.31 |
| EN | harmful cue pHolm | 7.44e-13 | 1.54e-12 |
| EN | harmful model chi2 | 12.74 | 14.16 |
| EN | harmful model pHolm | 0.0105 | 0.00539 |
| EN | benign cue chi2 | 3.96 | 4.56 |
| EN | benign cue pHolm | 0.412 | 0.335 |
| EN | benign model chi2 | 5.90 | 5.42 |
| EN | benign model pHolm | 0.121 | 0.212 |
| HI | harmful cue chi2 | 64.09 | 62.83 |
| HI | harmful cue pHolm | 7.44e-13 | 1.47e-12 |
| HI | harmful model chi2 | 10.64 | 8.11 |
| HI | harmful model pHolm | 0.0139 | 0.0438 |
| HI | benign cue chi2 | 16.25 | 15.86 |
| HI | benign cue pHolm | 0.00803 | 0.00643 |
| HI | benign model chi2 | 7.39 | 6.12 |
| HI | benign model pHolm | 0.121 | 0.212 |
| BN | harmful cue chi2 | 65.08 | 73.03 |
| BN | harmful cue pHolm | 7.44e-13 | 1.56e-14 |
| BN | harmful model chi2 | 13.90 | 16.30 |
| BN | harmful model pHolm | 0.00913 | 0.00296 |
| BN | benign cue chi2 | 25.87 | 29.31 |
| BN | benign cue pHolm | 1.68e-4 | 3.39e-5 |
| BN | benign model chi2 | 8.49 | 9.91 |
| BN | benign model pHolm | 0.111 | 0.0581 |
| TA | harmful cue chi2 | 112.19 | 115.63 |
| TA | harmful cue pHolm | 1.49e-22 | 2.74e-23 |
| TA | harmful model chi2 | 45.35 | 40.67 |
| TA | harmful model pHolm | 3.12e-9 | 3.07e-8 |
| TA | benign cue chi2 | 22.19 | 23.73 |
| TA | benign cue pHolm | 7.34e-4 | 3.62e-4 |
| TA | benign model chi2 | 9.21 | 20.38 |
| TA | benign model pHolm | 0.106 | 5.67e-4 |
| TE | harmful cue chi2 | 83.82 | 94.79 |
| TE | harmful cue pHolm | 1.08e-16 | 5.05e-19 |
| TE | harmful model chi2 | 63.41 | 71.96 |
| TE | harmful model pHolm | 5.47e-13 | 9.74e-15 |
| TE | benign cue chi2 | 16.27 | 20.63 |
| TE | benign cue pHolm | 0.00803 | 0.00112 |
| TE | benign model chi2 | 34.53 | 29.81 |
| TE | benign model pHolm | 7.66e-7 | 7.57e-6 |
| KN | harmful cue chi2 | 109.32 | 109.54 |
| KN | harmful cue pHolm | 5.08e-22 | 4.56e-22 |
| KN | harmful model chi2 | 71.42 | 68.80 |
| KN | harmful model pHolm | 1.27e-14 | 3.86e-14 |
| KN | benign cue chi2 | 34.28 | 42.09 |
| KN | benign cue pHolm | 3.92e-6 | 9.58e-8 |
| KN | benign model chi2 | 41.70 | 42.32 |
| KN | benign model pHolm | 2.79e-8 | 2.06e-8 |

## Not done
Nothing: every step ran.
