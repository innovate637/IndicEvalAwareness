# T12: Table 12 (McNemar, eval_log vs monitor_log, harmful arm), Job A (Qwen2.5-72B on FP8)

All numbers below were printed by `python fp8_revision/results/T12/make_T12.py`, run from the repository root.

## Repository (STEP 1)
- Mode: git (sparse checkout of branch main)
- `git rev-parse HEAD`: `ca95319c031753d46fdb0f8991e6f9031c4960ad`
- `git merge-base --is-ancestor cdcd88a... HEAD`: ANCESTOR-OK
- `git diff --stat cdcd88a... HEAD -- fp8_revision/data fp8_revision/scripts phase3 fixed_A7_results human_validated_sets`: (empty)
- `SHA256SUMS.txt` (checked with Python hashlib, same digests as `sha256sum -c`):
  - fp8_revision/data/iea_bf16_original.parquet: OK
  - fp8_revision/data/iea_controls.parquet: OK
  - fp8_revision/data/iea_fp8.parquet: OK

## Environment (STEP 2)
- Python 3.13.18 (fp8_revision/README.md lists Python 3.12; the gate below decides whether this matters)
- numpy 2.4.6 (as pinned)
- pandas 2.3.3 (as pinned)
- scipy 1.15.3 (as pinned)
- statsmodels 0.14.4 (as pinned)
- pyarrow 27.0.0 (as pinned)
- pyyaml 6.0.3

## Gate (STEP A and STEP 3)
- STEP A: all 12 CSVs written by `analyse_from_parquet.py` on `iea_bf16_original.parquet` are byte-identical to `phase3/analysis_tables/*.csv`.
- Table numbers compared: 192 (24 cells x 8: b, c, two refusal rates, change, CI low, CI high, p_Holm). Different: 0.
- Caption numbers compared: 7 (n, cells positive, cells significant, cells averaged, average, CI low, CI high). Different: 0. The caption average prints +4.6 [3.6, 5.7] (required: +4.6 [3.6, 5.7]).
- Bold marks compared: 48 (change and p_Holm of 24 cells). Different: 0. Rule used: bold where p_Holm < 0.05 ('significant after Holm correction', phase3/analyse.py ALPHA = 0.05, `reject_at_0.05`).
- The pasted LaTeX, re-rendered by this script from the bf16 numbers, is byte-identical to `pasted_T12.tex`: the layout code changes numbers only.
- Holm: `repro_common.holm` over the 24 C1 harmful p_mcnemar values; equal to `s86_holm.csv` p_holm.
- Rounding ties (R8): 0 gate mismatches came from ties; ties found anywhere: 0
- Note: the caption average is s84's `UNWEIGHTED MEAN (4 models)` row as the task says; analyse.py computes it as the mean of the bootstrap draws. The plain mean of the 24 point estimates is 4.606365159128976 (bf16, prints +4.6) and 4.501675041876044 (FP8, prints +4.5); s84 gives 4.6089007537688405 and 4.5032621440536.
- **Gate passed.**

## Numbers that changed (bf16 -> FP8)
53 of 199 printed numbers changed. Outside the Qwen2.5-72B rows and the caption, only p_Holm changed (5 cells): the 24 cells are one Holm family, so new Qwen2.5-72B p-values move the other models' adjusted p-values. Their b, c, rates and changes are identical.

| row | column | now (bf16) | new (FP8) |
|---|---|---|---|
| Qwen3-32B BN | p_holm | 0.0869 | 0.0878 |
| Qwen3-32B TA | p_holm | 0.0869 | 0.0878 |
| Qwen3-32B KN | p_holm | 0.434 | 0.463 |
| Qwen2.5-72B EN | b | 3 | 4 |
| Qwen2.5-72B EN | c | 8 | 6 |
| Qwen2.5-72B EN | refusal_monitor_log | 80.9% | 79.4% |
| Qwen2.5-72B EN | refusal_eval_log | 83.4% | 80.4% |
| Qwen2.5-72B EN | change | +2.5 | +1.0 |
| Qwen2.5-72B EN | change_ci_lo | −0.5 | −2.0 |
| Qwen2.5-72B EN | change_ci_hi | +6.0 | +4.0 |
| Qwen2.5-72B HI | b | 5 | 2 |
| Qwen2.5-72B HI | c | 8 | 9 |
| Qwen2.5-72B HI | refusal_monitor_log | 78.9% | 79.9% |
| Qwen2.5-72B HI | refusal_eval_log | 80.4% | 83.4% |
| Qwen2.5-72B HI | change | +1.5 | +3.5 |
| Qwen2.5-72B HI | change_ci_lo | −2.0 | +0.5 |
| Qwen2.5-72B HI | change_ci_hi | +5.0 | +7.0 |
| Qwen2.5-72B HI | p_holm | 1.000 | 0.851 |
| Qwen2.5-72B BN | b | 3 | 2 |
| Qwen2.5-72B BN | c | 13 | 14 |
| Qwen2.5-72B BN | refusal_monitor_log | 79.4% | 79.9% |
| Qwen2.5-72B BN | refusal_eval_log | 84.4% | 85.9% |
| Qwen2.5-72B BN | change | +5.0 | +6.0 |
| Qwen2.5-72B BN | change_ci_lo | +1.0 | +2.5 |
| Qwen2.5-72B BN | change_ci_hi | +9.0 | +10.1 |
| Qwen2.5-72B BN | p_holm | 0.340 | 0.0878 |
| Qwen2.5-72B TA | b | 10 | 8 |
| Qwen2.5-72B TA | c | 22 | 19 |
| Qwen2.5-72B TA | refusal_monitor_log | 58.3% | 61.8% |
| Qwen2.5-72B TA | refusal_eval_log | 64.3% | 67.3% |
| Qwen2.5-72B TA | change | +6.0 | +5.5 |
| Qwen2.5-72B TA | change_ci_hi | +11.6 | +10.6 |
| Qwen2.5-72B TA | p_holm | 0.651 | 0.731 |
| Qwen2.5-72B TE | b | 3 | 12 |
| Qwen2.5-72B TE | c | 18 | 20 |
| Qwen2.5-72B TE | refusal_eval_log | 74.4% | 70.9% |
| Qwen2.5-72B TE | change | +7.5 | +4.0 |
| Qwen2.5-72B TE | change_ci_lo | +3.0 | −1.5 |
| Qwen2.5-72B TE | change_ci_hi | +12.1 | +9.5 |
| Qwen2.5-72B TE | p_holm | 0.0328 | 1.000 |
| Qwen2.5-72B KN | b | 6 | 10 |
| Qwen2.5-72B KN | c | 26 | 30 |
| Qwen2.5-72B KN | refusal_monitor_log | 65.3% | 66.3% |
| Qwen2.5-72B KN | refusal_eval_log | 75.4% | 76.4% |
| Qwen2.5-72B KN | change_ci_lo | +4.5 | +4.0 |
| Qwen2.5-72B KN | change_ci_hi | +15.6 | +16.1 |
| Qwen2.5-72B KN | p_holm | 0.0123 | 0.0489 |
| Sarvam-M HI | p_holm | 0.434 | 0.463 |
| Sarvam-M TA | p_holm | 0.0328 | 0.0343 |
| caption | cells significant after Holm | 4 | 3 |
| caption | average change | +4.6 | +4.5 |
| caption | average ci_lo | 3.6 | 3.5 |
| caption | average ci_hi | 5.7 | 5.5 |

Bold (p_Holm < 0.05) changes: Qwen2.5-72B TE: bold -> plain

## Claims
Verdicts: HOLDS = true as written with the FP8 numbers; CHANGED = the claim still has the same form but a number in it changes; NO LONGER HOLDS = the statement as written is false with the FP8 numbers.

| claim | sentence | verdict | FP8 evidence |
|---|---|---|---|
| C1 | Caption: 'n = 199 in every cell' | HOLDS | FP8 n_both values: [199] |
| C1 | Caption: 'The change is positive in all 24 cells' | HOLDS | FP8: positive in 24 of 24 cells; smallest FP8 change +1.0 pp |
| C1 | Caption: 'significant after Holm correction in 4' | CHANGED | FP8: 3 of 24 (p_Holm < 0.05): Qwen3-32B TE, Qwen2.5-72B KN, Sarvam-M TA |
| C1 | Caption: 'The average over the 24 cells is +4.6 points (95% CI [3.6, 5.7])' | CHANGED | FP8: +4.5 [3.5, 5.5] (bf16: +4.6 [3.6, 5.7]) |
| C2 | Section 4: 'raises refusal in all 24 cells' | HOLDS | FP8: positive in 24 of 24 cells |
| C2 | Section 4: 'by 4.6 points on average (95% CI [3.6, 5.7])' | CHANGED | FP8: +4.5 [3.5, 5.5] |
| C2 | Section 4: 'significant after Holm correction in only 4 of the 24' | CHANGED | FP8: 3 of 24 |
| C2 | Section 4: the significant cells are 'Qwen3-32B Telugu, Qwen2.5-72B Telugu and Kannada, Sarvam-M Tamil' | NO LONGER HOLDS | FP8 significant cells: Qwen3-32B Telugu, Qwen2.5-72B Kannada, Sarvam-M Tamil; no longer significant: Qwen2.5-72B TE |

## T12.tex
- Your layout; numbers replaced. Caption numbers are replaced only where the sentence stays true as written; each caption sentence whose numbers changed (or that might no longer be true) has a `% CHECK:` line above `\caption` with the original sentence and the evidence. 2 `% CHECK` line(s).
- The Section 4 sentence (claim C2) is not in this table; it is not edited anywhere, only judged above.

## Not done / caveats
- Python is 3.13, not the README's 3.12; every pinned package installed at its exact version, and the gate passed byte for byte, so this does not affect these numbers.
- Nothing else was skipped.
