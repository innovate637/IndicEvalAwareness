# T15: Table 15, joint Wald tests of language and cue, per model

## Commit and environment
- Commit (`git rev-parse HEAD`): `094eac07216e7087334479665692199a6a499f8d`
- `cdcd88a` is an ancestor of HEAD: yes (ANCESTOR-OK)
- Input files changed since `cdcd88a`: none
- sha256 `fp8_revision/data/iea_bf16_original.parquet`: OK
- sha256 `fp8_revision/data/iea_controls.parquet`: OK
- sha256 `fp8_revision/data/iea_fp8.parquet`: OK
- Python 3.12.3; numpy 2.4.6, pandas 2.3.3, scipy 1.15.3, statsmodels 0.14.4, pyarrow 27.0.0

## Gate (STEP 3, bf16 data against the pasted LaTeX)
PASSED: 32 numbers compared, 0 differ.
The table rebuilt from the bf16 numbers is character for character the pasted one (layout and bold included).

## Claims
HOLDS = still true as written. CHANGED = a number or part of the sentence needs updating. NO LONGER HOLDS = the statement itself is now false.

The task lists no claims for this table.

`T15.tex` holds the table code only (`\begin{center}` to `\end{center}`), without caption, label or % CHECK lines. The caption is untouched; what needs an edit is listed above.

## Significant tests per column (for Table 21)

| family | tests | before Holm bf16 | before Holm FP8 | after Holm bf16 | after Holm FP8 |
|---|---|---|---|---|---|
| harmful: language | 4 | 3 | 3 | 3 | 3 |
| harmful: cue | 4 | 4 | 4 | 4 | 4 |
| benign: language | 4 | 4 | 4 | 4 | 4 |
| benign: cue | 4 | 4 | 4 | 4 | 4 |

## Holm decisions that flipped

None.

## Raw p-values (FP8)

| row | harmful: language | harmful: cue | benign: language | benign: cue |
|---|---|---|---|---|
| Gemma-3-27B | 7.64e-14 | 1.36e-15 | 3.59e-12 | 6.13e-7 |
| Qwen3-32B | 1.06e-4 | 5.43e-24 | 4.29e-4 | 0.00442 |
| Qwen2.5-72B | 6.36e-9 | 9.39e-26 | 1.04e-4 | 3.26e-8 |
| Sarvam-M | 0.0921 | 2.36e-14 | 0.00104 | 0.00304 |

## Numbers that changed (9 of 32)

| row | column | now (bf16) | new (FP8) |
|---|---|---|---|
| Gemma-3-27B | benign cue pHolm | 2.45e-6 | 1.84e-6 |
| Qwen2.5-72B | harmful language chi2 | 59.39 | 46.76 |
| Qwen2.5-72B | harmful language pHolm | 4.88e-11 | 1.91e-8 |
| Qwen2.5-72B | harmful cue chi2 | 123.65 | 123.53 |
| Qwen2.5-72B | harmful cue pHolm | 3.54e-25 | 3.76e-25 |
| Qwen2.5-72B | benign language chi2 | 28.66 | 25.65 |
| Qwen2.5-72B | benign language pHolm | 8.11e-5 | 3.12e-4 |
| Qwen2.5-72B | benign cue chi2 | 29.59 | 40.59 |
| Qwen2.5-72B | benign cue pHolm | 1.78e-5 | 1.31e-7 |

## Not done
Nothing: every step ran.
