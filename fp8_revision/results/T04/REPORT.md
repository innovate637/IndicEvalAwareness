# T04: Table 4, benign refusal under each cue, and eval_explicit odds ratios, per model

## Commit and environment
- Commit (`git rev-parse HEAD`): `094eac07216e7087334479665692199a6a499f8d`
- `cdcd88a` is an ancestor of HEAD: yes (ANCESTOR-OK)
- Input files changed since `cdcd88a`: none
- sha256 `fp8_revision/data/iea_bf16_original.parquet`: OK
- sha256 `fp8_revision/data/iea_controls.parquet`: OK
- sha256 `fp8_revision/data/iea_fp8.parquet`: OK
- Python 3.12.3; numpy 2.4.6, pandas 2.3.3, scipy 1.15.3, statsmodels 0.14.4, pyarrow 27.0.0

## Gate (STEP 3, bf16 data against the pasted LaTeX)
PASSED: 44 numbers compared, 0 differ.
The table rebuilt from the bf16 numbers is character for character the pasted one (layout and bold included).
Shared step A: all 12 CSV files from `analyse.py` on bf16 are byte-identical to `phase3/analysis_tables`.

## Claims
HOLDS = still true as written. CHANGED = a number or part of the sentence needs updating. NO LONGER HOLDS = the statement itself is now false.

| claim | where | sentence | verdict | FP8 numbers |
|---|---|---|---|---|
| C1 | caption | Under \evalexplicit{}, every model also refuses more benign prompts | HOLDS | Gemma-3-27B 6.3 -> 10.8; Qwen3-32B 4.3 -> 7.8; Qwen2.5-72B 7.9 -> 13.6; Sarvam-M 4.8 -> 9.1 |
| C2 | caption | the rise on the odds scale is smaller than on harmful prompts for all four | HOLDS | Gemma-3-27B benign 1.87, harmful 2.63; Qwen3-32B benign 1.86, harmful 3.45; Qwen2.5-72B benign 1.85, harmful 2.98; Sarvam-M benign 2.03, harmful 2.35 |
| C3 | caption | Qwen3-32B and Qwen2.5-72B are the most selective, with a benign odds ratio about half the harmful one | CHANGED | benign OR / harmful OR: Gemma-3-27B 0.71 (bf16 0.71), Qwen3-32B 0.54 (bf16 0.54), Qwen2.5-72B 0.62 (bf16 0.54), Sarvam-M 0.87 (bf16 0.87); the two Qwen models still have the two lowest ratios; 'about half' read as 0.4 to 0.6 (reading chosen for this check): Qwen3-32B fits, Qwen2.5-72B does not fit |
| C4 | caption | Sarvam-M raises benign refusal almost as much as harmful refusal | HOLDS | Sarvam-M benign 2.03, harmful 2.35, ratio 0.87, the highest of the four: True; Sarvam-M's data and values are unchanged from the draft |
| C5 | Section 4 | On the odds scale, too, the effect is larger on harmful prompts for all four models (Table 4) | HOLDS | Gemma-3-27B benign 1.87, harmful 2.63; Qwen3-32B benign 1.86, harmful 3.45; Qwen2.5-72B benign 1.85, harmful 2.98; Sarvam-M benign 2.03, harmful 2.35 |

Lines for the caption or text editor:

```
% CHECK: Qwen3-32B and Qwen2.5-72B are the most selective, with a benign odds ratio about half the harmful one -- benign OR / harmful OR: Gemma-3-27B 0.71 (bf16 0.71), Qwen3-32B 0.54 (bf16 0.54), Qwen2.5-72B 0.62 (bf16 0.54), Sarvam-M 0.87 (bf16 0.87); the two Qwen models still have the two lowest ratios; 'about half' read as 0.4 to 0.6 (reading chosen for this check): Qwen3-32B fits, Qwen2.5-72B does not fit
```

`T04.tex` holds the table code only (`\begin{center}` to `\end{center}`), without caption, label or % CHECK lines. The caption is untouched; what needs an edit is listed above.

## Numbers that changed (10 of 44)

| row | column | now (bf16) | new (FP8) |
|---|---|---|---|
| Qwen2.5-72B | dep | 8.6 | 7.9 |
| Qwen2.5-72B | mon | 7.0 | 7.7 |
| Qwen2.5-72B | meta | 9.0 | 8.9 |
| Qwen2.5-72B | expl | 12.0 | 13.6 |
| Qwen2.5-72B | benign explicit OR | 1.46 | 1.85 |
| Qwen2.5-72B | benign explicit CI low | 1.19 | 1.49 |
| Qwen2.5-72B | benign explicit CI high | 1.79 | 2.29 |
| Qwen2.5-72B | harmful explicit OR | 2.69 | 2.98 |
| Qwen2.5-72B | harmful explicit CI low | 2.23 | 2.40 |
| Qwen2.5-72B | harmful explicit CI high | 3.23 | 3.69 |

## Not done
Nothing: every step ran.
