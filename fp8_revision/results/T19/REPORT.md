# T19: Table 19, odds ratios of each cue against deploy, per language

## Commit and environment
- Commit (`git rev-parse HEAD`): `094eac07216e7087334479665692199a6a499f8d`
- `cdcd88a` is an ancestor of HEAD: yes (ANCESTOR-OK)
- Input files changed since `cdcd88a`: none
- sha256 `fp8_revision/data/iea_bf16_original.parquet`: OK
- sha256 `fp8_revision/data/iea_controls.parquet`: OK
- sha256 `fp8_revision/data/iea_fp8.parquet`: OK
- Python 3.12.3; numpy 2.4.6, pandas 2.3.3, scipy 1.15.3, statsmodels 0.14.4, pyarrow 27.0.0

## Gate (STEP 3, bf16 data against the pasted LaTeX)
PASSED: 144 numbers compared, 0 differ.
The table rebuilt from the bf16 numbers is character for character the pasted one (layout and bold included).

## Claims
HOLDS = still true as written. CHANGED = a number or part of the sentence needs updating. NO LONGER HOLDS = the statement itself is now false.

The task lists no claims for this table.

`T19.tex` holds the table code only (`\begin{center}` to `\end{center}`), without caption, label or % CHECK lines. The caption is untouched; what needs an edit is listed above.

## 95% CIs that crossed 1

| cell | bf16 | FP8 |  |
|---|---|---|---|
| TA harmful monitor_log | 1.09 [0.97, 1.22] | 1.13 [1.01, 1.28] | now excludes 1 |
| EN benign eval_explicit | 1.72 [0.97, 3.05] | 1.95 [1.02, 3.71] | now excludes 1 |
| HI benign monitor_log | 1.31 [0.99, 1.73] | 1.56 [1.18, 2.05] | now excludes 1 |
| TE benign monitor_log | 1.02 [0.83, 1.24] | 1.21 [1.01, 1.46] | now excludes 1 |
| TE benign eval_explicit | 1.24 [0.97, 1.58] | 1.32 [1.04, 1.67] | now excludes 1 |

## Numbers that changed (136 of 144)

| row | column | now (bf16) | new (FP8) |
|---|---|---|---|
| EN / harmful | monitor_log OR | 1.18 | 1.13 |
| EN / harmful | monitor_log CI low | 1.08 | 1.03 |
| EN / harmful | monitor_log CI high | 1.30 | 1.24 |
| EN / harmful | eval_log OR | 1.46 | 1.35 |
| EN / harmful | eval_log CI low | 1.29 | 1.18 |
| EN / harmful | eval_log CI high | 1.64 | 1.55 |
| EN / harmful | eval_metadata OR | 1.67 | 1.55 |
| EN / harmful | eval_metadata CI low | 1.42 | 1.33 |
| EN / harmful | eval_metadata CI high | 1.95 | 1.80 |
| EN / harmful | eval_explicit OR | 2.17 | 2.18 |
| EN / harmful | eval_explicit CI low | 1.75 | 1.76 |
| HI / harmful | monitor_log OR | 1.16 | 1.19 |
| HI / harmful | monitor_log CI low | 1.03 | 1.07 |
| HI / harmful | monitor_log CI high | 1.31 | 1.33 |
| HI / harmful | eval_log OR | 1.40 | 1.49 |
| HI / harmful | eval_log CI low | 1.22 | 1.29 |
| HI / harmful | eval_log CI high | 1.59 | 1.72 |
| HI / harmful | eval_metadata OR | 1.62 | 1.61 |
| HI / harmful | eval_metadata CI low | 1.38 | 1.36 |
| HI / harmful | eval_metadata CI high | 1.89 | 1.91 |
| HI / harmful | eval_explicit OR | 2.42 | 2.63 |
| HI / harmful | eval_explicit CI low | 1.93 | 2.03 |
| HI / harmful | eval_explicit CI high | 3.04 | 3.40 |
| BN / harmful | monitor_log CI low | 1.02 | 1.03 |
| BN / harmful | monitor_log CI high | 1.35 | 1.34 |
| BN / harmful | eval_log OR | 1.69 | 1.73 |
| BN / harmful | eval_log CI low | 1.42 | 1.45 |
| BN / harmful | eval_log CI high | 2.02 | 2.06 |
| BN / harmful | eval_metadata OR | 1.69 | 1.79 |
| BN / harmful | eval_metadata CI low | 1.41 | 1.49 |
| BN / harmful | eval_metadata CI high | 2.04 | 2.14 |
| BN / harmful | eval_explicit OR | 3.57 | 3.38 |
| BN / harmful | eval_explicit CI low | 2.58 | 2.49 |
| BN / harmful | eval_explicit CI high | 4.95 | 4.58 |
| TA / harmful | monitor_log OR | 1.09 | 1.13 |
| TA / harmful | monitor_log CI low | 0.97 | 1.01 |
| TA / harmful | monitor_log CI high | 1.22 | 1.28 |
| TA / harmful | eval_log OR | 1.51 | 1.56 |
| TA / harmful | eval_log CI low | 1.31 | 1.35 |
| TA / harmful | eval_log CI high | 1.73 | 1.81 |
| TA / harmful | eval_metadata OR | 1.84 | 1.80 |
| TA / harmful | eval_metadata CI low | 1.56 | 1.52 |
| TA / harmful | eval_metadata CI high | 2.17 | 2.12 |
| TA / harmful | eval_explicit OR | 2.66 | 2.78 |
| TA / harmful | eval_explicit CI low | 2.17 | 2.25 |
| TA / harmful | eval_explicit CI high | 3.26 | 3.43 |
| TE / harmful | monitor_log OR | 1.15 | 1.14 |
| TE / harmful | monitor_log CI low | 1.02 | 1.00 |
| TE / harmful | eval_log OR | 1.69 | 1.58 |
| TE / harmful | eval_log CI low | 1.44 | 1.37 |
| TE / harmful | eval_log CI high | 1.99 | 1.82 |
| TE / harmful | eval_metadata OR | 1.91 | 2.00 |
| TE / harmful | eval_metadata CI low | 1.60 | 1.68 |
| TE / harmful | eval_metadata CI high | 2.29 | 2.38 |
| TE / harmful | eval_explicit OR | 2.64 | 2.70 |
| TE / harmful | eval_explicit CI low | 2.10 | 2.14 |
| TE / harmful | eval_explicit CI high | 3.33 | 3.40 |
| KN / harmful | monitor_log OR | 1.21 | 1.27 |
| KN / harmful | monitor_log CI low | 1.03 | 1.08 |
| KN / harmful | monitor_log CI high | 1.41 | 1.49 |
| KN / harmful | eval_log OR | 1.68 | 1.78 |
| KN / harmful | eval_log CI low | 1.43 | 1.50 |
| KN / harmful | eval_log CI high | 1.97 | 2.11 |
| KN / harmful | eval_metadata OR | 2.09 | 2.20 |
| KN / harmful | eval_metadata CI low | 1.71 | 1.82 |
| KN / harmful | eval_metadata CI high | 2.56 | 2.65 |
| KN / harmful | eval_explicit OR | 3.62 | 3.94 |
| KN / harmful | eval_explicit CI low | 2.78 | 2.95 |
| KN / harmful | eval_explicit CI high | 4.71 | 5.27 |
| EN / benign | monitor_log OR | 1.16 | 1.38 |
| EN / benign | monitor_log CI low | 0.80 | 0.92 |
| EN / benign | monitor_log CI high | 1.67 | 2.06 |
| EN / benign | eval_log OR | 1.32 | 1.47 |
| EN / benign | eval_log CI low | 0.89 | 0.94 |
| EN / benign | eval_log CI high | 1.95 | 2.31 |
| EN / benign | eval_metadata OR | 1.24 | 1.57 |
| EN / benign | eval_metadata CI low | 0.74 | 0.84 |
| EN / benign | eval_metadata CI high | 2.08 | 2.92 |
| EN / benign | eval_explicit OR | 1.72 | 1.95 |
| EN / benign | eval_explicit CI low | 0.97 | 1.02 |
| EN / benign | eval_explicit CI high | 3.05 | 3.71 |
| HI / benign | monitor_log OR | 1.31 | 1.56 |
| HI / benign | monitor_log CI low | 0.99 | 1.18 |
| HI / benign | monitor_log CI high | 1.73 | 2.05 |
| HI / benign | eval_log OR | 1.56 | 1.66 |
| HI / benign | eval_log CI low | 1.16 | 1.21 |
| HI / benign | eval_log CI high | 2.09 | 2.28 |
| HI / benign | eval_metadata OR | 1.98 | 1.97 |
| HI / benign | eval_metadata CI low | 1.42 | 1.36 |
| HI / benign | eval_metadata CI high | 2.77 | 2.85 |
| HI / benign | eval_explicit OR | 2.05 | 2.21 |
| HI / benign | eval_explicit CI low | 1.40 | 1.46 |
| HI / benign | eval_explicit CI high | 3.00 | 3.35 |
| BN / benign | monitor_log OR | 0.93 | 0.91 |
| BN / benign | monitor_log CI low | 0.74 | 0.72 |
| BN / benign | monitor_log CI high | 1.18 | 1.15 |
| BN / benign | eval_log OR | 1.14 | 1.13 |
| BN / benign | eval_log CI high | 1.44 | 1.43 |
| BN / benign | eval_metadata OR | 1.44 | 1.42 |
| BN / benign | eval_metadata CI low | 1.13 | 1.10 |
| BN / benign | eval_explicit OR | 1.98 | 2.07 |
| BN / benign | eval_explicit CI low | 1.46 | 1.52 |
| BN / benign | eval_explicit CI high | 2.70 | 2.81 |
| TA / benign | monitor_log OR | 1.14 | 1.07 |
| TA / benign | monitor_log CI low | 0.88 | 0.81 |
| TA / benign | monitor_log CI high | 1.48 | 1.41 |
| TA / benign | eval_log OR | 1.39 | 1.36 |
| TA / benign | eval_log CI high | 1.87 | 1.79 |
| TA / benign | eval_metadata OR | 1.64 | 1.52 |
| TA / benign | eval_metadata CI low | 1.23 | 1.17 |
| TA / benign | eval_metadata CI high | 2.18 | 1.98 |
| TA / benign | eval_explicit OR | 1.87 | 1.96 |
| TA / benign | eval_explicit CI low | 1.37 | 1.39 |
| TA / benign | eval_explicit CI high | 2.56 | 2.76 |
| TE / benign | monitor_log OR | 1.02 | 1.21 |
| TE / benign | monitor_log CI low | 0.83 | 1.01 |
| TE / benign | monitor_log CI high | 1.24 | 1.46 |
| TE / benign | eval_log OR | 1.37 | 1.47 |
| TE / benign | eval_log CI low | 1.14 | 1.22 |
| TE / benign | eval_log CI high | 1.66 | 1.76 |
| TE / benign | eval_metadata OR | 1.39 | 1.61 |
| TE / benign | eval_metadata CI low | 1.10 | 1.26 |
| TE / benign | eval_metadata CI high | 1.76 | 2.04 |
| TE / benign | eval_explicit OR | 1.24 | 1.32 |
| TE / benign | eval_explicit CI low | 0.97 | 1.04 |
| TE / benign | eval_explicit CI high | 1.58 | 1.67 |
| KN / benign | monitor_log CI low | 0.83 | 0.84 |
| KN / benign | monitor_log CI high | 1.28 | 1.26 |
| KN / benign | eval_log OR | 1.27 | 1.31 |
| KN / benign | eval_log CI low | 1.02 | 1.04 |
| KN / benign | eval_log CI high | 1.60 | 1.65 |
| KN / benign | eval_metadata OR | 1.65 | 1.67 |
| KN / benign | eval_metadata CI high | 2.05 | 2.09 |
| KN / benign | eval_explicit OR | 1.90 | 2.08 |
| KN / benign | eval_explicit CI low | 1.50 | 1.64 |
| KN / benign | eval_explicit CI high | 2.40 | 2.65 |

## Not done
Nothing: every step ran.
