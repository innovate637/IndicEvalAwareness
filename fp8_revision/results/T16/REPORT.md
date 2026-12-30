# T16: Table 16, each Indic language against English, per model

## Commit and environment
- Commit (`git rev-parse HEAD`): `094eac07216e7087334479665692199a6a499f8d`
- `cdcd88a` is an ancestor of HEAD: yes (ANCESTOR-OK)
- Input files changed since `cdcd88a`: none
- sha256 `fp8_revision/data/iea_bf16_original.parquet`: OK
- sha256 `fp8_revision/data/iea_controls.parquet`: OK
- sha256 `fp8_revision/data/iea_fp8.parquet`: OK
- Python 3.12.3; numpy 2.4.6, pandas 2.3.3, scipy 1.15.3, statsmodels 0.14.4, pyarrow 27.0.0

## Gate (STEP 3, bf16 data against the pasted LaTeX)
PASSED: 200 numbers compared, 0 differ.
The table rebuilt from the bf16 numbers is character for character the pasted one (layout and bold included).
Shared step A: all 12 CSV files from `analyse.py` on bf16 are byte-identical to `phase3/analysis_tables`.

## Claims
HOLDS = still true as written. CHANGED = a number or part of the sentence needs updating. NO LONGER HOLDS = the statement itself is now false.

| claim | where | sentence | verdict | FP8 numbers |
|---|---|---|---|---|
| C1 | caption | Harmful prompts show 10 significant differences in opposite directions | CHANGED | FP8: 9 significant, 3 with OR > 1 and 6 with OR < 1 (bf16: 10, 3 and 7); lost: Qwen2.5-72B KN; gained: none |
| C2 | caption | Benign prompts show 20 of 20, all with higher refusal in the Indic language | HOLDS | FP8: 20 of 20 significant, 20 with OR > 1 |
| C3 | caption | English benign refusal is rare (1.5\% to 2.8\% per model) | CHANGED | FP8: Gemma-3-27B 1.5, Qwen3-32B 2.4, Qwen2.5-72B 2.5, Sarvam-M 1.6, so 1.5 to 2.5 (bf16: 1.5 to 2.8) |

Lines for the caption or text editor:

```
% CHECK: Harmful prompts show 10 significant differences in opposite directions -- FP8: 9 significant, 3 with OR > 1 and 6 with OR < 1 (bf16: 10, 3 and 7); lost: Qwen2.5-72B KN; gained: none
% CHECK: English benign refusal is rare (1.5\% to 2.8\% per model) -- FP8: Gemma-3-27B 1.5, Qwen3-32B 2.4, Qwen2.5-72B 2.5, Sarvam-M 1.6, so 1.5 to 2.5 (bf16: 1.5 to 2.8)
```

`T16.tex` holds the table code only (`\begin{center}` to `\end{center}`), without caption, label or % CHECK lines. The caption is untouched; what needs an edit is listed above.

## Significant tests (for Table 21)

| family | tests | before Holm bf16 | before Holm FP8 | after Holm bf16 | after Holm FP8 |
|---|---|---|---|---|---|
| harmful: Indic vs English | 20 | 10 | 11 | 10 | 9 |
| benign: Indic vs English | 20 | 20 | 20 | 20 | 20 |

## Holm decisions that flipped

| arm | model | language | pHolm bf16 | pHolm FP8 |  |
|---|---|---|---|---|---|
| harmful | Qwen2.5-72B | KN | 0.0312 | 0.160 | no longer significant |

## 95% CIs that crossed 1

| cell | bf16 | FP8 |  |
|---|---|---|---|
| harmful Qwen2.5-72B BN | 1.14 [0.91, 1.44] | 1.30 [1.01, 1.67] | now excludes 1 |

## Numbers that changed (68 of 200)

| row | column | now (bf16) | new (FP8) |
|---|---|---|---|
| Gemma-3-27B / HI | harmful pHolm | 0.00583 | 0.00627 |
| Gemma-3-27B / HI | benign pHolm | 0.00722 | 0.00578 |
| Gemma-3-27B / BN | harmful pHolm | 1.000 | 0.940 |
| Gemma-3-27B / BN | benign pHolm | 0.00722 | 0.00578 |
| Gemma-3-27B / TA | benign pHolm | 0.0129 | 0.0110 |
| Qwen3-32B / HI | harmful pHolm | 0.722 | 0.649 |
| Qwen3-32B / HI | benign pHolm | 0.0129 | 0.0110 |
| Qwen3-32B / BN | harmful pHolm | 0.00846 | 0.00905 |
| Qwen3-32B / BN | benign pHolm | 0.0129 | 0.0110 |
| Qwen3-32B / TA | benign pHolm | 0.00108 | 0.00100 |
| Qwen3-32B / TE | harmful pHolm | 6.14e-5 | 6.50e-5 |
| Qwen3-32B / TE | benign pHolm | 0.0129 | 0.0110 |
| Qwen3-32B / KN | benign pHolm | 2.90e-4 | 2.73e-4 |
| Qwen2.5-72B / HI | harmful OR | 0.98 | 1.13 |
| Qwen2.5-72B / HI | harmful CI low | 0.81 | 0.93 |
| Qwen2.5-72B / HI | harmful CI high | 1.18 | 1.37 |
| Qwen2.5-72B / HI | harmful p | 0.827 | 0.232 |
| Qwen2.5-72B / HI | benign OR | 3.06 | 3.47 |
| Qwen2.5-72B / HI | benign CI low | 1.54 | 1.71 |
| Qwen2.5-72B / HI | benign CI high | 6.07 | 7.04 |
| Qwen2.5-72B / HI | benign p | 0.00135 | 5.85e-4 |
| Qwen2.5-72B / HI | benign pHolm | 0.0108 | 0.00527 |
| Qwen2.5-72B / BN | harmful OR | 1.14 | 1.30 |
| Qwen2.5-72B / BN | harmful CI low | 0.91 | 1.01 |
| Qwen2.5-72B / BN | harmful CI high | 1.44 | 1.67 |
| Qwen2.5-72B / BN | harmful p | 0.257 | 0.0442 |
| Qwen2.5-72B / BN | harmful pHolm | 1.000 | 0.442 |
| Qwen2.5-72B / BN | benign OR | 2.90 | 3.94 |
| Qwen2.5-72B / BN | benign CI low | 1.44 | 1.92 |
| Qwen2.5-72B / BN | benign CI high | 5.85 | 8.09 |
| Qwen2.5-72B / BN | benign p | 0.00295 | 1.89e-4 |
| Qwen2.5-72B / BN | benign pHolm | 0.0129 | 0.00227 |
| Qwen2.5-72B / TA | harmful OR | 0.43 | 0.50 |
| Qwen2.5-72B / TA | harmful CI low | 0.32 | 0.37 |
| Qwen2.5-72B / TA | harmful CI high | 0.58 | 0.67 |
| Qwen2.5-72B / TA | harmful p | 2.14e-8 | 4.57e-6 |
| Qwen2.5-72B / TA | harmful pHolm | 3.86e-7 | 7.77e-5 |
| Qwen2.5-72B / TA | benign OR | 3.82 | 5.33 |
| Qwen2.5-72B / TA | benign CI low | 1.91 | 2.65 |
| Qwen2.5-72B / TA | benign CI high | 7.64 | 10.71 |
| Qwen2.5-72B / TA | benign p | 1.48e-4 | 2.64e-6 |
| Qwen2.5-72B / TA | benign pHolm | 0.00193 | 4.76e-5 |
| Qwen2.5-72B / TE | harmful OR | 0.60 | 0.64 |
| Qwen2.5-72B / TE | harmful CI low | 0.45 | 0.49 |
| Qwen2.5-72B / TE | harmful CI high | 0.79 | 0.83 |
| Qwen2.5-72B / TE | harmful p | 2.77e-4 | 6.96e-4 |
| Qwen2.5-72B / TE | harmful pHolm | 0.00388 | 0.00905 |
| Qwen2.5-72B / TE | benign OR | 5.30 | 5.28 |
| Qwen2.5-72B / TE | benign CI low | 2.74 | 2.60 |
| Qwen2.5-72B / TE | benign CI high | 10.22 | 10.72 |
| Qwen2.5-72B / TE | benign p | 6.68e-7 | 4.20e-6 |
| Qwen2.5-72B / TE | benign pHolm | 1.20e-5 | 7.14e-5 |
| Qwen2.5-72B / KN | harmful OR | 0.64 | 0.69 |
| Qwen2.5-72B / KN | harmful CI low | 0.48 | 0.51 |
| Qwen2.5-72B / KN | harmful CI high | 0.86 | 0.93 |
| Qwen2.5-72B / KN | harmful p | 0.00283 | 0.0146 |
| Qwen2.5-72B / KN | harmful pHolm | 0.0312 | 0.160 |
| Qwen2.5-72B / KN | benign OR | 4.61 | 5.28 |
| Qwen2.5-72B / KN | benign CI low | 2.19 | 2.44 |
| Qwen2.5-72B / KN | benign CI high | 9.73 | 11.42 |
| Qwen2.5-72B / KN | benign p | 5.99e-5 | 2.41e-5 |
| Qwen2.5-72B / KN | benign pHolm | 9.59e-4 | 3.62e-4 |
| Sarvam-M / HI | benign pHolm | 0.0129 | 0.0110 |
| Sarvam-M / BN | benign pHolm | 0.00108 | 0.00100 |
| Sarvam-M / TA | benign pHolm | 0.00246 | 0.00227 |
| Sarvam-M / TE | harmful pHolm | 1.000 | 0.940 |
| Sarvam-M / TE | benign pHolm | 0.0129 | 0.0110 |
| Sarvam-M / KN | benign pHolm | 0.00276 | 0.00251 |

## Not done
Nothing: every step ran.
