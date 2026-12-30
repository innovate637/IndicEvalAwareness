# F2: Figure 2, pooled cue odds ratios (harmful and benign)

## Commit and environment
- Commit (`git rev-parse HEAD`): `094eac07216e7087334479665692199a6a499f8d`
- `cdcd88a` is an ancestor of HEAD: yes (ANCESTOR-OK)
- Input files changed since `cdcd88a`: none
- sha256 `fp8_revision/data/iea_bf16_original.parquet`: OK
- sha256 `fp8_revision/data/iea_controls.parquet`: OK
- sha256 `fp8_revision/data/iea_fp8.parquet`: OK
- Python 3.12.3; numpy 2.4.6, pandas 2.3.3, scipy 1.15.3, statsmodels 0.14.4, pyarrow 27.0.0, matplotlib 3.11.2

## Gate (STEP 3)
PASSED: 8 printed values compared, 0 differ.

## Claims

| claim | where | sentence | verdict | FP8 numbers |
|---|---|---|---|---|
| C1 | caption | Every cue raises the odds of refusal more on harmful prompts (orange) than on benign prompts (blue), and the effect is largest for eval_explicit | HOLDS | eval_explicit harmful 2.944 vs benign 1.980; eval_metadata harmful 1.832 vs benign 1.675; eval_log harmful 1.587 vs benign 1.407; monitor_log harmful 1.173 vs benign 1.146. Point estimates only: the two monitor_log intervals overlap almost fully |

## Printed values

| arm | cue | now (bf16) | new (FP8) | FP8 95% CI |
|---|---|---|---|---|
| harmful | eval_explicit | 2.85 | 2.94 | [2.43, 3.56] |
| harmful | eval_metadata | 1.82 | 1.83 | [1.64, 2.04] |
| harmful | eval_log | 1.58 | 1.59 | [1.45, 1.74] |
| harmful | monitor_log | 1.16 | 1.17 | [1.10, 1.25] |
| benign | eval_explicit | 1.83 | 1.98 | [1.57, 2.49] |
| benign | eval_metadata | 1.63 | 1.67 | [1.40, 2.01] |
| benign | eval_log | 1.36 | 1.41 | [1.20, 1.65] |
| benign | monitor_log | 1.08 | 1.15 | [1.01, 1.30] |

## Attached figure against bf16
The points and CI ends in `attached_F2.pdf`, read back from its drawing coordinates, equal the bf16 values to two decimals in 24 of 24 cases.

## Differences between F2.pdf and the attached figure
- The values: points, intervals and printed numbers are FP8.
- The attached figure plots values already rounded to two decimals; F2.pdf plots the unrounded values (at most 0.005 on the odds-ratio axis, not visible at print size).
- Fonts: the attached figure uses Times New Roman and Courier New; this run used Liberation Serif and Liberation Mono. The script picks the originals by itself on a computer that has them.
- Page size, axis, ticks, gridlines, line widths, colours, marker sizes, label positions and legend were copied from the attached file's coordinates.

## Not done
Nothing: every step ran.
