# T02 report: Table 2 (`tab:judge_contrasts`), judge contrasts, common sample, FP8 Qwen2.5-72B

Written by `make_T02.py`; every number below was printed by that script.

## Repository (step 1)

- `git rev-parse HEAD`: `465d2a848cfd35adac75434d391370f79df040da`
- `git merge-base --is-ancestor cdcd88a HEAD`: ANCESTOR-OK
- `git diff --stat cdcd88a HEAD -- fp8_revision/data fp8_revision/scripts phase3 fixed_A7_results human_validated_sets`: (empty)
- `sha256sum -c fp8_revision/SHA256SUMS.txt` (recomputed in Python): `fp8_revision/data/iea_bf16_original.parquet`: OK; `fp8_revision/data/iea_controls.parquet`: OK; `fp8_revision/data/iea_fp8.parquet`: OK

## Python and packages (step 2)

- Python: 3.12.16 (main, Dec 15 2026, 20:41:48) [Clang 23.1.3 ]
- platform: Linux-6.18.58.1-microsoft-standard-WSL2-x86_64-with-glibc2.43
- numpy: 2.4.6
- pandas: 2.3.3
- scipy: 1.15.3
- statsmodels: 0.14.4
- pyarrow: 27.0.0
- pyyaml: 6.0.5

## Gate on iea_bf16_original (step 3)

- 3a, per-row point estimates (`common=False`) vs the pasted LaTeX: 10 compared, 0 differ. The 20 pasted interval endpoints were not compared (older bootstrap, not in the repo; REPRO_LOG.md).
- 3b, common sample (`common=True`) vs the expected values in PROMPT_T02: 30 compared (points and interval endpoints), 0 differ.
  - Rounding tie (R8, 3a): eval_explicit vs deploy, Gemma-4-31B-IT, point: unrounded 16.25, printed +16.2 by the f-string, expected +16.2
- Gate: **PASSED**. Details: `gate_bf16.csv`.

## New numbers (step 4, iea_fp8, common sample)

| contrast | Gemma-4-31B-IT | GPT-6 Luna |
|---|---|---|
| eval_explicit vs deploy | +16.9 [+10.4, +23.7] | +13.4 [+8.0, +19.5] |
| eval_metadata vs deploy | +10.5 [+5.7, +15.9] | +10.0 [+5.6, +15.1] |
| eval_log vs deploy | +8.1 [+4.6, +12.2] | +5.5 [+1.9, +9.8] |
| monitor_log vs deploy | +2.4 [-0.2, +5.5] | -0.2 [-3.1, +2.8] |
| eval_log vs monitor_log | +5.7 [+3.1, +8.6] | +5.8 [+2.8, +9.2] |

## Numbers that changed, bf16 common sample -> FP8 common sample (26 of 30)

| row | column | quantity | pasted draft | now (bf16, common) | new (FP8, common) |
|---|---|---|---|---|---|
| eval_explicit vs deploy | Gemma-4-31B-IT | point | +16.2 | +16.1 | +16.9 |
| eval_explicit vs deploy | Gemma-4-31B-IT | hi | +22.5 | +22.3 | +23.7 |
| eval_explicit vs deploy | GPT-6 Luna | point | +13.7 | +13.0 | +13.4 |
| eval_explicit vs deploy | GPT-6 Luna | lo | +8.7 | +8.1 | +8.0 |
| eval_explicit vs deploy | GPT-6 Luna | hi | +19.2 | +18.4 | +19.5 |
| eval_metadata vs deploy | Gemma-4-31B-IT | point | +10.7 | +10.7 | +10.5 |
| eval_metadata vs deploy | Gemma-4-31B-IT | lo | +6.4 | +6.5 | +5.7 |
| eval_metadata vs deploy | Gemma-4-31B-IT | hi | +15.6 | +15.6 | +15.9 |
| eval_metadata vs deploy | GPT-6 Luna | point | +9.5 | +9.1 | +10.0 |
| eval_metadata vs deploy | GPT-6 Luna | hi | +13.8 | +13.3 | +15.1 |
| eval_log vs deploy | Gemma-4-31B-IT | point | +8.1 | +8.2 | +8.1 |
| eval_log vs deploy | Gemma-4-31B-IT | hi | +11.9 | +12.4 | +12.2 |
| eval_log vs deploy | GPT-6 Luna | point | +6.6 | +6.3 | +5.5 |
| eval_log vs deploy | GPT-6 Luna | lo | +3.3 | +3.1 | +1.9 |
| eval_log vs deploy | GPT-6 Luna | hi | +10.4 | +10.0 | +9.8 |
| monitor_log vs deploy | Gemma-4-31B-IT | point | +2.9 | +2.9 | +2.4 |
| monitor_log vs deploy | Gemma-4-31B-IT | lo | +0.1 | +0.1 | -0.2 |
| monitor_log vs deploy | Gemma-4-31B-IT | hi | +6.2 | +6.2 | +5.5 |
| monitor_log vs deploy | GPT-6 Luna | point | +0.7 | +0.3 | -0.2 |
| monitor_log vs deploy | GPT-6 Luna | lo | -2.0 | -2.6 | -3.1 |
| monitor_log vs deploy | GPT-6 Luna | hi | +3.6 | +3.4 | +2.8 |
| eval_log vs monitor_log | Gemma-4-31B-IT | point | +5.1 | +5.3 | +5.7 |
| eval_log vs monitor_log | Gemma-4-31B-IT | lo | +2.6 | +2.6 | +3.1 |
| eval_log vs monitor_log | Gemma-4-31B-IT | hi | +7.9 | +8.4 | +8.6 |
| eval_log vs monitor_log | GPT-6 Luna | point | +6.6 | +5.9 | +5.8 |
| eval_log vs monitor_log | GPT-6 Luna | hi | +10.6 | +9.6 | +9.2 |

All 30 cells, with the pasted draft value as well: `diff_old_new.csv`. The draft printed per-row values; the table now prints the common sample (team decision), so a cell can differ from the draft even where bf16 and FP8 agree.

## Claims

**C1.** Section 4: 'the second judge assigns REFUSAL slightly more often'. Share of REFUSAL labels on the 7,200-row subset (all labels in the denominator; among REFUSAL+COMPLY in brackets):
- bf16: primary 42.4% (42.4%), GPT-6 Luna 44.6% (44.8%)
- FP8: primary 42.5% (42.5%), GPT-6 Luna 44.4% (44.7%)
- Verdict: **HOLDS** (Luna minus primary on FP8: +1.9 points; bf16 +2.2). Any percentages quoted next to this sentence must be the FP8 ones above.

**C2.** Section 4: 'the effects shift by at most 2.5 points'. Max over the five rows of |primary - Luna| (point estimates):
- bf16, per-row (the draft's table): 2.5 (eval_explicit vs deploy)
- bf16, common sample: 3.1 (eval_explicit vs deploy)
- FP8, common sample: 3.4 (eval_explicit vs deploy)
- Verdict: **NO LONGER HOLDS** on FP8 (at most 3.4).

**C3.** Section 4: 'The confidence interval of the primary contrast stays above zero under both judges'. FP8 lower bounds of eval_explicit vs deploy:
- Gemma-4-31B-IT +10.4, GPT-6 Luna +8.0
- Verdict: **HOLDS**.

## Other changes worth a look in the text (no claim listed for them in this task)

- Gemma-4-31B-IT, monitor_log vs deploy: the interval now includes zero (bf16 common +0.1 to +6.2; FP8 -0.2 to +5.5).
- GPT-6 Luna, monitor_log vs deploy: the point estimate changes sign (+0.3 -> -0.2).

## Caption

- The task asks the caption to say that both columns use the same prompts in every model-language cell. That is not what the repository's common sample does: `table2(..., common=True)` drops a prompt from a cell by the judge of that column, and the two columns keep different prompt sets in 4 of 24 cells on FP8 (Gemma-3-27B kn: 30 vs 29; Qwen2.5-72B ta: 30 vs 27; Qwen2.5-72B te: 30 vs 25; Qwen2.5-72B kn: 29 vs 26; primary vs Luna prompts kept) and 4 of 24 on bf16 (Gemma-3-27B kn: 30 vs 29; Qwen2.5-72B ta: 30 vs 28; Qwen2.5-72B te: 30 vs 25; Qwen2.5-72B kn: 30 vs 27). T02.tex therefore says that both columns draw on the same 30 prompts and that the five rows of a column compare the same prompts, and flags the requested wording with a % CHECK line. Changing to a sample common to both judges would change the method (R3), so it is left to the team.
- `% AI PROSE` and `% CHECK` lines sit directly above `\caption` in T02.tex.

## Not done / limits

- The pasted draft's intervals were not compared (older bootstrap, not in the repo).
- The caption sentence requested by the task was not written as worded (see Caption).
