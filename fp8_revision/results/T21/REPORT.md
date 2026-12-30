# T21 — Table 21 (number of significant tests before and after Holm), Job A (Qwen2.5-72B → FP8)

Produced by `python fp8_revision/results/T21/make_T21.py` (run from the repository root).

## 1. Repository and integrity checks
- Mode: git clone (sparse checkout), branch `main`
- `git rev-parse HEAD`: `23e8b4a58bdaa69f6b58ca27a16d1e626621dad9`
- `cdcd88a` is an ancestor of HEAD: ANCESTOR-OK
- `git diff --stat cdcd88a HEAD -- <files read here>`: (empty, OK)
- sha256 `fp8_revision/data/iea_bf16_original.parquet`: OK
- sha256 `fp8_revision/data/iea_controls.parquet`: OK
- sha256 `fp8_revision/data/iea_fp8.parquet`: OK

## 2. Environment
- Python 3.13.18 (README: 3.12)
- numpy 2.4.6 (asked: 2.4.6)
- pandas 2.3.3 (asked: 2.3.3)
- scipy 1.15.3 (asked: 1.15.3)
- statsmodels 0.14.4 (asked: 0.14.4)
- pyarrow 27.0.0 (asked: 27.0.0)
- PyYAML 6.0.3 (asked: any)

## 3. Shared step A (phase3/analyse.py on the data files)
- bf16 CSVs byte-identical to `phase3/analysis_tables`: 12 of 12

## 4. Reproduce-first gate (iea_bf16_original)
- Numbers compared: 43 (39 table cells in rows 1-13 + 4 caption numbers); differences: 0
- Not compared: the 9 cells of the three A1 rows (they come from task J2).
- R8 (rounding ties) does not apply: every number in this table is an integer count of p < 0.05.

## 5. New numbers (iea_fp8)
- Numbers recomputed: 43; changed: 8

| row | column | now (bf16) | new (FP8) |
|---|---|---|---|
| McNemar, secondary contrast | significant before Holm | 11 | 10 |
| McNemar, secondary contrast | significant after Holm | 4 | 3 |
| Cochran's Q, benign | significant before Holm | 13 | 16 |
| Cochran's Q, benign | significant after Holm | 7 | 9 |
| GEE, Indic vs English, harmful | significant before Holm | 10 | 11 |
| GEE, Indic vs English, harmful | significant after Holm | 10 | 9 |
| GEE joint test, benign: model, per language | significant after Holm | 2 | 3 |
| caption: primary McNemar C2, benign | significant after Holm | 3 | 6 |

## 6. Claims
- **C1** (caption: "...give 23 of 24 significant cells on harmful prompts and 3 of 24 on benign prompts after correction"): **CHANGED**. FP8: 23 of 24 harmful, 6 of 24 benign (bf16 recomputed: 23 of 24 and 3 of 24). A `% CHECK` line is above `\caption` in T21.tex; the caption text is unchanged.

## 7. Robustness: p-values within [0.04, 0.06] (raw or Holm), where a last-digit shift could flip a count
- bf16: 5
  - McNemar, secondary contrast / qwen25-72b-instruct|ta: p = 0.0501025, pHolm = 0.651332
  - Cochran's Q, benign / gemma3-27b-it|te: p = 0.00253997, pHolm = 0.0457194
  - Cochran's Q, benign / sarvam-m|kn: p = 0.0429985, pHolm = 0.515983
  - caption: primary McNemar C2, benign / qwen25-72b-instruct|bn: p = 0.0490417, pHolm = 0.784668
  - caption: primary McNemar C2, benign / sarvam-m|kn: p = 0.0490417, pHolm = 0.784668
- fp8: 10
  - McNemar, secondary contrast / qwen25-72b-instruct|ta: p = 0.052239, pHolm = 0.731346
  - McNemar, secondary contrast / qwen25-72b-instruct|kn: p = 0.00222143, pHolm = 0.0488715
  - Cochran's Q, benign / gemma3-27b-it|te: p = 0.00253997, pHolm = 0.0406395
  - Cochran's Q, benign / qwen25-72b-instruct|en: p = 0.0404277, pHolm = 0.404277
  - Cochran's Q, benign / sarvam-m|kn: p = 0.0429985, pHolm = 0.404277
  - GEE, Indic vs English, harmful / qwen25-72b-instruct|bn: p = 0.0442483, pHolm = 0.442483
  - GEE joint test, harmful: model, per language / hi: p = 0.043752, pHolm = 0.043752
  - GEE joint test, benign: model, per language / bn: p = 0.0193605, pHolm = 0.0580816
  - caption: primary McNemar C2, benign / qwen25-72b-instruct|ta: p = 0.0409596, pHolm = 0.573434
  - caption: primary McNemar C2, benign / sarvam-m|kn: p = 0.0490417, pHolm = 0.637543

## 8. Not done / notes
- The three A1 rows (safety_only / eval_capability McNemar) were not recomputed (task J2). In T21.tex they keep the pasted numbers, with a `%` comment line above them.
- Python 3.13.18 was used instead of 3.12 (the pinned package versions installed). The bf16 gate passed, so the difference does not affect these counts.
