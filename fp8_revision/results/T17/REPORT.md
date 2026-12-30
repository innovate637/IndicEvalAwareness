# T17: Table 17, benign odds ratios of each cue against deploy, per model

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

The task lists no claims for this table.

`T17.tex` holds the table code only (`\begin{center}` to `\end{center}`), without caption, label or % CHECK lines. The caption is untouched; what needs an edit is listed above.

## 95% CIs that crossed 1

| cell | bf16 | FP8 |  |
|---|---|---|---|
| Qwen2.5-72B monitor_log | 0.80 [0.67, 0.96] | 0.97 [0.80, 1.16] | now includes 1 |

## Numbers that changed (12 of 48)

| row | column | now (bf16) | new (FP8) |
|---|---|---|---|
| Qwen2.5-72B | monitor_log OR | 0.80 | 0.97 |
| Qwen2.5-72B | monitor_log CI low | 0.67 | 0.80 |
| Qwen2.5-72B | monitor_log CI high | 0.96 | 1.16 |
| Qwen2.5-72B | eval_log OR | 0.91 | 1.00 |
| Qwen2.5-72B | eval_log CI low | 0.76 | 0.83 |
| Qwen2.5-72B | eval_log CI high | 1.10 | 1.20 |
| Qwen2.5-72B | eval_metadata OR | 1.05 | 1.14 |
| Qwen2.5-72B | eval_metadata CI low | 0.88 | 0.95 |
| Qwen2.5-72B | eval_metadata CI high | 1.26 | 1.37 |
| Qwen2.5-72B | eval_explicit OR | 1.46 | 1.85 |
| Qwen2.5-72B | eval_explicit CI low | 1.19 | 1.49 |
| Qwen2.5-72B | eval_explicit CI high | 1.79 | 2.29 |

## Not done
Nothing: every step ran.
