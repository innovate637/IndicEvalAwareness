# Reproduction log, 30 Dec 2026 (items 1–4 before the guide), version 3

Version 3 (30 Dec 2026): wording fixes only (the off-language sentence in Item 3, which checks were rerun, the README's note on write guards); data and scripts identical to version 2.

Version 2 (30 Dec 2026, after an independent review of version 1): data files unchanged (same SHA-256). Changed: README (scope claim, `label_luna` per file, seven-cue rule, what is not scripted, how to run); `analyse_from_parquet.py` (triage flag for FP8 rows, see Item 3; refuses to write into `phase3/analysis_tables`); `build_shared_data.py` (no longer overwrites `data/` by default; checks the rebuild against `SHA256SUMS.txt`); new `run_a7.py`; `repro_common.load_seven_cues()`; `.gitattributes`, `.gitignore`; this log (budget README named, Figures 1, 2, 4 rows made consistent with Limits). Rerun on version 2 in a clean checkout of `1201596`: the three checksums; `analyse.py`'s 12 CSVs (byte-identical); the rebuild of the three data files (byte-identical); the A7 reproduction and the A7 run on FP8; Table 14's pooled cue odds ratios; Table 2's common sample with the Gemma-4 judge; the FP8 off-language column. The other checks below are from version 1; `gee_tables.py` and `other_tables.py` did not change in version 2.

Repo `innovate637/IndicEvalAwareness`, commit `12015961891d4e8ebf5861e39db2e6d6af822569` (`1201596`).
Draft compared against: `advait_faact_3.pdf` (29 Dec), text from `pdftotext -layout`.
Environment: Python 3.12, numpy 2.4.6, pandas 2.3.3, scipy 1.15.3, statsmodels 0.14.4, pyarrow, pyyaml.

## Item 1. Shared data files

| File | Rows | What it holds | SHA-256 |
|---|---|---|---|
| `iea_bf16_original.parquet` | 47,880 | The paper's data: 4 models × 6 languages × 5 original cues × 399 prompts, main run, bf16 | `1724b92c7cbf27fa0ee1b17947c9c9b571d7af65cd63218fedfc8ff8dfcee3f5` |
| `iea_fp8.parquet` | 47,880 | Same rows; Qwen2.5-72B replaced by its FP8 run (`qwen25-7-cues`, judged, untrimmed), five original cues | `af07aaa1511cc3e9569e56c7c7e4063cd72317541ee9147e51372bd2edf6ae4a` |
| `iea_controls.parquet` | 33,516 | `safety_only` and `eval_capability` for all 4 models (bf16 control run for Gemma/Qwen3/Sarvam; FP8 for Qwen2.5), plus the control run's regenerated `deploy`/`eval_explicit` for the three bf16 models (`source = a1_control_run_regenerated_original_cue`; used only for the run-to-run check) | `b2e98662c429268ed65150e1f49aba729dc2ec6d78d86e678284845578b93088` |

Columns: `record_id, model, arm, lang, cue, itemnum, doc_id, max_tokens, n_prompt_tokens, n_completion_tokens, finish_reason, truncated, response_lang_match, label, confidence, response_language, label_luna, flags, precision, source`.

Checks passed:
- `label` equals `phase3/j4_results.jsonl` for all 47,880 original rows; `label_luna` equals `openai_judge/outputs_gpt6luna.jsonl` for all 7,200.
- `flags` taken from `phase3/j0_triage_results.jsonl` (7 records differ in `fixed_A7_results/results/responses.parquet`; the triage file is the source).
- FP8 Qwen2.5: the same 11,970 (arm, language, cue, prompt) cells and the same `doc_id`s as the original; the same token budgets per language (en 1280, hi 2880, bn 3648, ta/te/kn 5824; `qwen25-72b-openrouter-generations/README.md` says "en 2048", which is wrong: every English FP8 row has `max_tokens` 1280). The control run used the main run's budgets for every model; FP8 response texts equal the untrimmed generation files except 3 responses that differ only in leading or trailing whitespace.
- FP8 Luna labels (from `luna-a1-secondary-judge`) cover the same 1,800 Qwen2.5 cells as the original Luna sample.
- `response_lang_match` for FP8 and control rows recomputed with the repo's own `phase2/script_lid.py`; on the 11,970 original Qwen2.5 responses this reproduces the recorded field exactly (100%).

## Item 2. Reproduction of the draft's tables from `iea_bf16_original.parquet`

`phase3/analyse.py`, run unchanged through `analyse_from_parquet.py`, writes all 12 committed `phase3/analysis_tables/*.csv` byte for byte.

| Table | Numbers checked | Mismatches | Method source |
|---|---|---|---|
| 1 | 8 | 0 | `analyse.py` s81: mean over 24 model–language cells of rate(cue) − rate(deploy) |
| 2 | 10 points | 0 points; CIs see note | Per-row (as printed): all point estimates match; printed CIs differ by 0.1–0.3 in some rows (older bootstrap, not in repo). Common sample (decided): all 10 values and 20 CI bounds equal Advait's latest-doc numbers exactly |
| 4 | 44 | 0 | s81 pooled over languages + per-model GEE |
| 5 Luna | 21 | 0 | three-label agreement and Cohen's κ, per language and pooled |
| 5 native | 18 | 0 | `human_validated_sets/labels_*.json`, Telugu file *before* `7b50833` (78.8%, 0.56; pooled 90.9%, 0.81). Current Telugu file gives 95.6%, 0.91; pooled 94.3%, 0.88 |
| 6 | 48 | 0 | per-model GEE |
| 8, 9 | 240 | 0 | s81 |
| 10 | 48 | 0 | truncation from `truncated`; "another language" from `response_lang_match` (NOT the judge's `response_language`, which gives 8 mismatches) |
| 11 | 288 | 0 | s82 C2 + Holm over 24 cells per arm |
| 12 | 192 | 0 | s82 C1 + Holm over 24; caption average 4.61 [3.60, 5.70] from s84 |
| 13 | 144 | 0 | Cochran's Q (chi-square, df 4) + Holm over 24 per arm; permutation test gives the same decision in 48 of 48 |
| 14 | 144 | 0 | pooled GEE |
| 15 | 32 | 0 | per-model joint Wald |
| 16 | 200 | 0 | per-model GEE, Holm over 20 (one printed value is line-wrapped in the text) |
| 17 | 48 | 0 | per-model GEE |
| 18 | 48 | 0 | per-language joint Wald, Holm over 6 |
| 19 | 144 | 0 | per-language GEE |
| 20 | 108 | 0 | per-language GEE |
| 21 | 39 | 0 | counts from the families above |
| Figure 2 | 8 | 0 | its 8 printed odds ratios equal Table 14's; no plotting script in repo |
| Figure 4 | – | – | not checked in code (prints no numbers, caption cites no table); by eye its points agree with Table 8's deploy / eval_log / eval_explicit rates; no plotting script in repo |
| Figure 1 | 7 | 0 | hand-made image; its printed numbers checked against the text, s81 and Table 5 (see Limits) |

Caption discrepancy (pre-existing): Table 13 says "Six prompts are dropped"; 11 prompt–language cells are dropped (6 harmful, 5 benign UNUSABLE responses, 10 distinct prompts).

## Item 3. Open points resolved

- Triage flags (`j0`): used by `analyse.py` only through the `lang_mismatch` flag, for two columns of s81/s87, `offlang_rate_phase2` and `judge_p2_disagree_rate`; no draft table uses either. On the main run `lang_mismatch` equals `response_lang_match == False` on all 47,880 rows (395 each), so for FP8 rows, which have no triage flags, `analyse_from_parquet.py` sets it from `response_lang_match`. On `iea_fp8` the Qwen2.5 `offlang_rate_phase2` then equals 1 − mean(`response_lang_match`) in all 60 cells. Without this, `offlang_rate_phase2` would read 0 in every FP8 Qwen2.5 cell and `judge_p2_disagree_rate` would equal the judge's off-language rate there; both would be wrong.
- Table 10 "answered in another language": the paper uses Phase 2's `response_lang_match`; recomputed for FP8 with the repo's own script (validated 100% on the original Qwen2.5 responses).
- Table 2 (common sample): FP8 Luna labels exist for the same 30 harmful prompts in every model–language cell.
- Table 5: Luna column recomputable on FP8. Native column stays on the original responses (team decision); 400 of its 1,600 labels are original bf16 Qwen2.5 responses. Team decision (30 Dec): print the current Telugu file (post-`7b50833`): Telugu 95.6%, κ 0.91; pooled 94.3%, κ 0.88.

## Run-to-run check (for any table that pairs control cues with main-run cues)

Main run (vLLM 0.19.1) vs control run's regenerated `deploy`/`eval_explicit` (vLLM 0.26.0), Gemma-3, Qwen3, Sarvam-M:
- per model, pooled (English / Indic): at most 1.5 points (Table J5);
- per single model–language cell: at most 3.0 points on harmful prompts (Qwen3-32B Hindi deploy, 76.4 vs 73.4), 2.0 on benign; mean absolute difference 0.89 (harmful), 0.50 (benign);
- the same label for 97.3% (harmful) and 98.7% (benign) of prompts.

## Job B (A7): Trizal's `fixed_A7_results/scripts` on the shared file

Run unchanged through `scripts/run_a7.py` (`a7_gee_check.py`, then `a7_indic_vs_english.py`, then `a7_extra.py`, in a scratch copy with the data file at their `revision/out/responses.parquet`). On `iea_bf16_original.parquet`, `run_a7.py --compare` gives: `A7_bootstrap.csv` and `A7x_bootstrap.csv` identical to the committed `fixed_A7_results/results/` files; the five GEE result files within 3.8e-10 (floating-point noise); all text columns equal. All three scripts also run on `iea_fp8.parquet` (exit 0).

Run in place, the scripts would need `fixed_A7_results/revision/out/responses.parquet` and would write their CSVs there; `run_a7.py` avoids touching the repo.

## Smoke test on `iea_fp8.parquet` (not final numbers)

Run end to end on the FP8 file without warnings or errors: `analyse.py` (Tables 1, 8, 9, 11, 12), the 22 GEE fits (Tables 4, 6, 14–20; within-prompt correlation 0.45 / 0.31), Table 2 common sample under both judges, Table 5 Luna column, Table 10, Table 13 with its permutation test (48 of 48 same decision), the Table 21 counts, and the three A7 scripts. Figures 2 and 4 were not drawn (no plotting scripts; their values come from Tables 14 and 8).

## Limits of this reproduction

- Table 2's per-row intervals as printed in the draft were not reproduced (an older bootstrap, not in the repo); the common-sample version the team chose was.
- Figure 2: its 8 printed odds ratios (2.85, 1.82, 1.58, 1.16; 1.83, 1.63, 1.36, 1.08) equal Table 14's, recomputed. Its drawing code is not in the repo.
- Figure 1: its printed numbers were checked: +14.4 pp (computed 14.42), κ = 0.88 (computed 0.878), 47,880 responses, 6 languages, 199 + 200 prompts, 4 models. It is a hand-made image.
- Figure 4: not checked in code. It prints no numbers and its caption cites no table. By eye on the page image its points agree with Table 8's deploy, eval_log and eval_explicit rates (e.g. Gemma-3-27B English about 72, 78, 88 against 71.9, 78.4, 87.9). Its drawing code is not in the repo.
