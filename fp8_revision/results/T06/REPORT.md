# T06: Table 6, harmful odds ratios of each cue against deploy, per model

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
| C1 | caption | each fit uses 5,970 responses (199 prompts) | CHANGED | FP8 responses per fit: Gemma-3-27B 5,970, Qwen3-32B 5,970, Qwen2.5-72B 5,967, Sarvam-M 5,964 (199 prompts in each). Proposed wording: 'each fit uses 5,964 to 5,970 responses (199 prompts) after excluding UNUSABLE labels' |
| C2 | Section 4 | monitor_log has no significant effect for Qwen2.5-72B or Sarvam-M (Appendix D) | HOLDS | Qwen2.5-72B 1.10 [0.9912, 1.2154], p = 0.073, CI includes 1; Sarvam-M 1.10 [0.9888, 1.2244], p = 0.079, CI includes 1 |
| C3 | Section 4 | Sarvam-M's harmful-prompt odds ratio for eval_metadata (1.28) is below that for eval_log (1.52) | HOLDS | FP8 file: eval_metadata 1.28, eval_log 1.52 (Sarvam-M data unchanged) |

Lines for the caption or text editor:

```
% CHECK: each fit uses 5,970 responses (199 prompts) -- FP8 responses per fit: Gemma-3-27B 5,970, Qwen3-32B 5,970, Qwen2.5-72B 5,967, Sarvam-M 5,964 (199 prompts in each). Proposed wording: 'each fit uses 5,964 to 5,970 responses (199 prompts) after excluding UNUSABLE labels'
```

`T06.tex` holds the table code only (`\begin{center}` to `\end{center}`), without caption, label or % CHECK lines. The caption is untouched; what needs an edit is listed above.

## Responses in each per-model fit

| model | bf16 | FP8 |
|---|---|---|
| Gemma-3-27B | 5,970 | 5,970 |
| Qwen3-32B | 5,970 | 5,970 |
| Qwen2.5-72B | 5,970 | 5,967 |
| Sarvam-M | 5,964 | 5,964 |

## 95% CIs that crossed 1

None.

## Numbers that changed (12 of 48)

| row | column | now (bf16) | new (FP8) |
|---|---|---|---|
| Qwen2.5-72B | monitor_log OR | 1.06 | 1.10 |
| Qwen2.5-72B | monitor_log CI low | 0.96 | 0.99 |
| Qwen2.5-72B | monitor_log CI high | 1.16 | 1.22 |
| Qwen2.5-72B | eval_log OR | 1.42 | 1.45 |
| Qwen2.5-72B | eval_log CI low | 1.28 | 1.30 |
| Qwen2.5-72B | eval_log CI high | 1.57 | 1.61 |
| Qwen2.5-72B | eval_metadata OR | 1.86 | 1.89 |
| Qwen2.5-72B | eval_metadata CI low | 1.60 | 1.63 |
| Qwen2.5-72B | eval_metadata CI high | 2.15 | 2.20 |
| Qwen2.5-72B | eval_explicit OR | 2.69 | 2.98 |
| Qwen2.5-72B | eval_explicit CI low | 2.23 | 2.40 |
| Qwen2.5-72B | eval_explicit CI high | 3.23 | 3.69 |

## Not done
Nothing: every step ran.
