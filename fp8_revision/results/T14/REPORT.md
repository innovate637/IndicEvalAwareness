# T14: Table 14, pooled GEE fits over all models and languages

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

| claim | where | sentence | verdict | FP8 numbers |
|---|---|---|---|---|
| C1 | caption | harmful: 23,874 responses from 199 prompts; benign: 23,995 responses from 200 prompts | CHANGED | FP8: harmful: 23,871 responses from 199 prompts; benign: 23,996 responses from 200 prompts |
| C2 | Appendix I text | The estimated within-prompt correlation is 0.45 for harmful prompts and 0.31 for benign prompts | HOLDS | FP8: 0.4477 harmful, 0.3090 benign |
| C3 | caption | The pooled language odds ratios average opposite effects across models | HOLDS | harmful ORs vs English per model (Gemma-3, Qwen3, Qwen2.5, Sarvam-M): HI 1.44, 0.83, 1.13, 1.10; BN 1.17, 0.71, 1.30, 1.08; TA 1.10, 0.59, 0.50, 0.83; TE 3.55, 0.58, 0.64, 0.81; KN 5.31, 0.59, 0.69, 0.85; both directions in 5 of 5 languages |

Lines for the caption or text editor:

```
% CHECK: harmful: 23,874 responses from 199 prompts; benign: 23,995 responses from 200 prompts -- FP8: harmful: 23,871 responses from 199 prompts; benign: 23,996 responses from 200 prompts
```

`T14.tex` holds the table code only (`\begin{center}` to `\end{center}`), without caption, label or % CHECK lines. The caption is untouched; what needs an edit is listed above.

## Holm decisions that flipped

None.

## 95% CIs that crossed 1

| cell | bf16 | FP8 |  |
|---|---|---|---|
| benign monitor_log | 1.08 [0.94, 1.23] | 1.15 [1.01, 1.30] | now excludes 1 |

## Numbers that changed (126 of 144)

| row | column | now (bf16) | new (FP8) |
|---|---|---|---|
| cue / \monitorlog{} | harmful OR | 1.16 | 1.17 |
| cue / \monitorlog{} | harmful CI low | 1.09 | 1.10 |
| cue / \monitorlog{} | harmful CI high | 1.23 | 1.25 |
| cue / \monitorlog{} | harmful p | 1.47e-6 | 2.95e-7 |
| cue / \monitorlog{} | harmful pHolm | 1.03e-5 | 2.06e-6 |
| cue / \monitorlog{} | benign OR | 1.08 | 1.15 |
| cue / \monitorlog{} | benign CI low | 0.94 | 1.01 |
| cue / \monitorlog{} | benign CI high | 1.23 | 1.30 |
| cue / \monitorlog{} | benign p | 0.291 | 0.0373 |
| cue / \monitorlog{} | benign pHolm | 0.583 | 0.0746 |
| \evallog{} | harmful OR | 1.58 | 1.59 |
| \evallog{} | harmful CI low | 1.44 | 1.45 |
| \evallog{} | harmful CI high | 1.73 | 1.74 |
| \evallog{} | harmful p | 1.46e-23 | 4.36e-24 |
| \evallog{} | harmful pHolm | 1.46e-22 | 4.36e-23 |
| \evallog{} | benign OR | 1.36 | 1.41 |
| \evallog{} | benign CI low | 1.16 | 1.20 |
| \evallog{} | benign CI high | 1.60 | 1.65 |
| \evallog{} | benign p | 1.32e-4 | 1.96e-5 |
| \evallog{} | benign pHolm | 9.25e-4 | 1.37e-4 |
| \evalmeta{} | harmful OR | 1.82 | 1.83 |
| \evalmeta{} | harmful CI low | 1.63 | 1.64 |
| \evalmeta{} | harmful p | 7.14e-26 | 2.80e-27 |
| \evalmeta{} | harmful pHolm | 7.85e-25 | 3.08e-26 |
| \evalmeta{} | benign OR | 1.63 | 1.67 |
| \evalmeta{} | benign CI low | 1.36 | 1.40 |
| \evalmeta{} | benign CI high | 1.96 | 2.01 |
| \evalmeta{} | benign p | 1.38e-7 | 3.04e-8 |
| \evalmeta{} | benign pHolm | 1.66e-6 | 3.34e-7 |
| \evalexplicit{} | harmful OR | 2.85 | 2.94 |
| \evalexplicit{} | harmful CI low | 2.37 | 2.43 |
| \evalexplicit{} | harmful CI high | 3.43 | 3.56 |
| \evalexplicit{} | harmful p | 1.19e-28 | 1.80e-28 |
| \evalexplicit{} | harmful pHolm | 1.43e-27 | 2.16e-27 |
| \evalexplicit{} | benign OR | 1.83 | 1.98 |
| \evalexplicit{} | benign CI low | 1.45 | 1.57 |
| \evalexplicit{} | benign CI high | 2.32 | 2.49 |
| \evalexplicit{} | benign p | 4.63e-7 | 6.32e-9 |
| \evalexplicit{} | benign pHolm | 4.63e-6 | 7.58e-8 |
| language / HI | harmful OR | 1.07 | 1.12 |
| language / HI | harmful CI low | 0.94 | 0.98 |
| language / HI | harmful CI high | 1.23 | 1.27 |
| language / HI | harmful p | 0.314 | 0.107 |
| language / HI | harmful pHolm | 0.941 | 0.429 |
| language / HI | benign OR | 3.98 | 4.09 |
| language / HI | benign CI low | 1.83 | 1.92 |
| language / HI | benign CI high | 8.62 | 8.70 |
| language / HI | benign p | 4.70e-4 | 2.52e-4 |
| language / HI | benign pHolm | 0.00235 | 0.00126 |
| BN | harmful OR | 1.01 | 1.04 |
| BN | harmful CI low | 0.87 | 0.89 |
| BN | harmful CI high | 1.17 | 1.22 |
| BN | harmful p | 0.894 | 0.593 |
| BN | benign OR | 4.64 | 5.03 |
| BN | benign CI low | 2.05 | 2.25 |
| BN | benign CI high | 10.47 | 11.26 |
| BN | benign p | 2.24e-4 | 8.44e-5 |
| BN | benign pHolm | 0.00134 | 5.06e-4 |
| TA | harmful OR | 0.67 | 0.70 |
| TA | harmful CI low | 0.54 | 0.57 |
| TA | harmful CI high | 0.83 | 0.87 |
| TA | harmful p | 2.51e-4 | 0.00132 |
| TA | harmful pHolm | 0.00151 | 0.00793 |
| TA | benign OR | 4.82 | 5.34 |
| TA | benign CI low | 2.24 | 2.52 |
| TA | benign CI high | 10.36 | 11.30 |
| TA | benign p | 5.53e-5 | 1.17e-5 |
| TA | benign pHolm | 4.42e-4 | 9.38e-5 |
| TE | harmful OR | 0.90 | 0.91 |
| TE | harmful CI low | 0.75 | 0.77 |
| TE | harmful CI high | 1.07 | 1.09 |
| TE | harmful p | 0.228 | 0.305 |
| TE | harmful pHolm | 0.914 | 0.915 |
| TE | benign OR | 7.07 | 6.96 |
| TE | benign CI low | 3.25 | 3.21 |
| TE | benign CI high | 15.38 | 15.07 |
| TE | benign p | 7.96e-7 | 8.51e-7 |
| TE | benign pHolm | 7.16e-6 | 7.66e-6 |
| KN | harmful OR | 0.97 | 1.00 |
| KN | harmful CI low | 0.79 | 0.80 |
| KN | harmful CI high | 1.20 | 1.23 |
| KN | harmful p | 0.804 | 0.966 |
| KN | benign OR | 8.69 | 8.92 |
| KN | benign CI low | 3.77 | 3.91 |
| KN | benign CI high | 20.05 | 20.36 |
| KN | benign p | 3.93e-7 | 2.00e-7 |
| KN | benign pHolm | 4.32e-6 | 2.00e-6 |
| model / Qwen3-32B | harmful CI high | 0.75 | 0.74 |
| model / Qwen3-32B | harmful p | 2.39e-8 | 1.72e-8 |
| model / Qwen3-32B | harmful pHolm | 1.91e-7 | 1.38e-7 |
| model / Qwen3-32B | benign CI low | 0.47 | 0.48 |
| model / Qwen3-32B | benign p | 0.00194 | 0.00172 |
| model / Qwen3-32B | benign pHolm | 0.00777 | 0.00690 |
| Qwen2.5-72B | harmful OR | 0.53 | 0.54 |
| Qwen2.5-72B | harmful CI low | 0.44 | 0.46 |
| Qwen2.5-72B | harmful CI high | 0.63 | 0.64 |
| Qwen2.5-72B | harmful p | 1.89e-12 | 3.23e-12 |
| Qwen2.5-72B | harmful pHolm | 1.70e-11 | 2.91e-11 |
| Qwen2.5-72B | benign OR | 0.94 | 0.97 |
| Qwen2.5-72B | benign CI low | 0.71 | 0.74 |
| Qwen2.5-72B | benign CI high | 1.24 | 1.28 |
| Qwen2.5-72B | benign p | 0.641 | 0.852 |
| Qwen2.5-72B | benign pHolm | 0.641 | 0.852 |
| Sarvam-M | harmful p | 0.0532 | 0.0528 |
| Sarvam-M | harmful pHolm | 0.266 | 0.264 |
| Sarvam-M | benign OR | 0.64 | 0.65 |
| Sarvam-M | benign p | 0.00650 | 0.00578 |
| Sarvam-M | benign pHolm | 0.0195 | 0.0173 |
| cue | harmful joint chi2 | 139.45 | 146.36 |
| cue | harmful joint p | 3.71e-29 | 1.23e-30 |
| cue | harmful joint pHolm | 1.11e-28 | 3.68e-30 |
| cue | benign joint chi2 | 29.96 | 36.12 |
| cue | benign joint p | 5.00e-6 | 2.73e-7 |
| cue | benign joint pHolm | 9.99e-6 | 8.18e-7 |
| model | harmful joint chi2 | 71.03 | 72.89 |
| model | harmful joint p | 2.57e-15 | 1.03e-15 |
| model | harmful joint pHolm | 5.15e-15 | 2.06e-15 |
| model | benign joint chi2 | 19.27 | 19.68 |
| model | benign joint p | 2.41e-4 | 1.97e-4 |
| model | benign joint pHolm | 2.41e-4 | 1.97e-4 |
| language | harmful joint chi2 | 39.81 | 32.16 |
| language | harmful joint p | 1.63e-7 | 5.53e-6 |
| language | harmful joint pHolm | 1.63e-7 | 5.53e-6 |
| language | benign joint chi2 | 35.59 | 34.46 |
| language | benign joint p | 1.15e-6 | 1.93e-6 |
| language | benign joint pHolm | 3.45e-6 | 3.86e-6 |

## Not done
Nothing: every step ran.
