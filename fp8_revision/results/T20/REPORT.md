# T20: Table 20, odds ratios of each model against Gemma-3-27B, per language

## Commit and environment
- Commit (`git rev-parse HEAD`): `094eac07216e7087334479665692199a6a499f8d`
- `cdcd88a` is an ancestor of HEAD: yes (ANCESTOR-OK)
- Input files changed since `cdcd88a`: none
- sha256 `fp8_revision/data/iea_bf16_original.parquet`: OK
- sha256 `fp8_revision/data/iea_controls.parquet`: OK
- sha256 `fp8_revision/data/iea_fp8.parquet`: OK
- Python 3.12.3; numpy 2.4.6, pandas 2.3.3, scipy 1.15.3, statsmodels 0.14.4, pyarrow 27.0.0

## Gate (STEP 3, bf16 data against the pasted LaTeX)
PASSED: 108 numbers compared, 0 differ.
The table rebuilt from the bf16 numbers is character for character the pasted one (layout and bold included).

## Claims
HOLDS = still true as written. CHANGED = a number or part of the sentence needs updating. NO LONGER HOLDS = the statement itself is now false.

The task lists no claims for this table.

`T20.tex` holds the table code only (`\begin{center}` to `\end{center}`), without caption, label or % CHECK lines. The caption is untouched; what needs an edit is listed above.

## 95% CIs that crossed 1

| cell | bf16 | FP8 |  |
|---|---|---|---|
| HI harmful Qwen2.5-72B | 0.80 [0.65, 0.97] | 0.86 [0.71, 1.05] | now includes 1 |
| BN benign Qwen2.5-72B | 1.31 [0.90, 1.91] | 1.57 [1.08, 2.28] | now excludes 1 |

## Numbers that changed (46 of 108)

| row | column | now (bf16) | new (FP8) |
|---|---|---|---|
| EN / harmful | Qwen2.5-72B OR | 1.17 | 1.10 |
| EN / harmful | Qwen2.5-72B CI low | 0.93 | 0.87 |
| EN / harmful | Qwen2.5-72B CI high | 1.45 | 1.38 |
| HI / harmful | Qwen2.5-72B OR | 0.80 | 0.86 |
| HI / harmful | Qwen2.5-72B CI low | 0.65 | 0.71 |
| HI / harmful | Qwen2.5-72B CI high | 0.97 | 1.05 |
| BN / harmful | Qwen2.5-72B OR | 1.13 | 1.21 |
| BN / harmful | Qwen2.5-72B CI low | 0.86 | 0.92 |
| BN / harmful | Qwen2.5-72B CI high | 1.49 | 1.58 |
| TA / harmful | Qwen2.5-72B OR | 0.46 | 0.50 |
| TA / harmful | Qwen2.5-72B CI low | 0.34 | 0.38 |
| TA / harmful | Qwen2.5-72B CI high | 0.61 | 0.65 |
| TE / harmful | Qwen2.5-72B CI high | 0.31 | 0.30 |
| TE / harmful | Sarvam-M OR | 0.32 | 0.31 |
| KN / harmful | Qwen3-32B OR | 0.17 | 0.16 |
| KN / harmful | Qwen2.5-72B CI low | 0.09 | 0.08 |
| KN / harmful | Sarvam-M OR | 0.23 | 0.22 |
| KN / harmful | Sarvam-M CI low | 0.14 | 0.13 |
| KN / harmful | Sarvam-M CI high | 0.38 | 0.37 |
| EN / benign | Qwen3-32B CI low | 0.89 | 0.88 |
| EN / benign | Qwen3-32B CI high | 2.96 | 2.98 |
| EN / benign | Qwen2.5-72B OR | 1.90 | 1.69 |
| EN / benign | Qwen2.5-72B CI low | 0.76 | 0.69 |
| EN / benign | Qwen2.5-72B CI high | 4.73 | 4.14 |
| EN / benign | Sarvam-M CI low | 0.43 | 0.42 |
| EN / benign | Sarvam-M CI high | 2.66 | 2.69 |
| HI / benign | Qwen3-32B CI high | 1.63 | 1.64 |
| HI / benign | Qwen2.5-72B CI low | 1.12 | 1.09 |
| HI / benign | Qwen2.5-72B CI high | 2.21 | 2.27 |
| BN / benign | Qwen2.5-72B OR | 1.31 | 1.57 |
| BN / benign | Qwen2.5-72B CI low | 0.90 | 1.08 |
| BN / benign | Qwen2.5-72B CI high | 1.91 | 2.28 |
| TA / benign | Qwen3-32B CI low | 1.19 | 1.18 |
| TA / benign | Qwen3-32B CI high | 3.10 | 3.12 |
| TA / benign | Qwen2.5-72B OR | 2.18 | 2.70 |
| TA / benign | Qwen2.5-72B CI low | 1.27 | 1.67 |
| TA / benign | Qwen2.5-72B CI high | 3.74 | 4.36 |
| TA / benign | Sarvam-M OR | 1.56 | 1.57 |
| TA / benign | Sarvam-M CI high | 2.54 | 2.55 |
| TE / benign | Qwen3-32B CI low | 0.23 | 0.22 |
| TE / benign | Qwen2.5-72B OR | 0.76 | 0.67 |
| TE / benign | Qwen2.5-72B CI low | 0.52 | 0.45 |
| TE / benign | Qwen2.5-72B CI high | 1.12 | 1.01 |
| KN / benign | Qwen3-32B CI low | 0.21 | 0.22 |
| KN / benign | Qwen2.5-72B CI low | 0.32 | 0.33 |
| KN / benign | Qwen2.5-72B CI high | 0.66 | 0.65 |

## Not done
Nothing: every step ran.
