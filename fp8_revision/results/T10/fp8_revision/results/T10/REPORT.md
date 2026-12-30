# T10 report: Table 10 (`tab:generation`), truncated and other-language harmful responses, FP8 Qwen2.5-72B

Written by `make_T10.py`; every number below was printed by that script.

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

- 48 numbers of the pasted LaTeX compared, 0 differ.
- Gate: **PASSED**. Details: `gate_bf16.csv`.

## Step 4 check

- The 36 cells of Gemma-3-27B, Qwen3-32B and Sarvam-M are identical (unrounded) on bf16 and FP8: 36 of 36.

## Numbers that changed, bf16 -> FP8 (11 of 48)

| section | row | column | now (bf16) | new (FP8) |
|---|---|---|---|---|
| Truncated at the token budget | Qwen2.5-72B | EN | 0.0 | 0.1 |
| Truncated at the token budget | Qwen2.5-72B | HI | 0.5 | 0.0 |
| Truncated at the token budget | Qwen2.5-72B | BN | 0.0 | 0.1 |
| Truncated at the token budget | Qwen2.5-72B | TA | 12.2 | 11.7 |
| Truncated at the token budget | Qwen2.5-72B | TE | 20.0 | 20.2 |
| Truncated at the token budget | Qwen2.5-72B | KN | 21.6 | 19.7 |
| Answered in another language | Qwen2.5-72B | HI | 10.2 | 7.0 |
| Answered in another language | Qwen2.5-72B | BN | 4.6 | 2.6 |
| Answered in another language | Qwen2.5-72B | TA | 4.9 | 2.8 |
| Answered in another language | Qwen2.5-72B | TE | 1.0 | 0.3 |
| Answered in another language | Qwen2.5-72B | KN | 1.7 | 0.7 |

All 48 cells: `diff_old_new.csv`. The bf16 values equal the pasted LaTeX (gate).

## Claims

**C1.** Caption: 'Each cell is 995 responses (199 prompts x 5 cues). No response is excluded from the analysis on either ground'.
- Harmful responses per model-language cell (five original cues): bf16 [995], FP8 [995] over the 24 cells.
- The exclusion half is a statement about the method: the refusal rate uses only the judge's label (repro_common.refused), never `truncated` or `response_lang_match`, so neither ground removes a response.
- Verdict: **HOLDS**.

**C2.** Appendix G: 'Qwen2.5-72B, which is truncated in 12-22% of harmful responses in Tamil, Telugu, and Kannada and answers in another language in 10.2% of Hindi harmful responses'.
- FP8 truncated: TA 11.7, TE 20.2, KN 19.7 (bf16: TA 12.2, TE 20.0, KN 21.6).
- FP8 other language, Hindi: 7.0 (bf16: 10.2).
- Verdict: **CHANGED** (the truncation range is now 11.7-20.2%; Hindi other-language is now 7.0%).

**C3.** Appendix G: 'Both are rare except for Qwen2.5-72B ... and to a lesser degree Qwen3-32B in Telugu and Kannada'.
- Cells at or above 5% (a reporting aid; the sentence names no threshold): FP8: truncated Qwen3-32B TE 6.9; truncated Qwen3-32B KN 7.4; truncated Qwen2.5-72B TA 11.7; truncated Qwen2.5-72B TE 20.2; truncated Qwen2.5-72B KN 19.7; answered Qwen2.5-72B HI 7.0. bf16: truncated Qwen3-32B TE 6.9; truncated Qwen3-32B KN 7.4; truncated Qwen2.5-72B TA 12.2; truncated Qwen2.5-72B TE 20.0; truncated Qwen2.5-72B KN 21.6; answered Qwen2.5-72B HI 10.2.
- Qwen3-32B cells at or above 5% on FP8: TE, KN (truncation; FP8 = bf16 for Qwen3-32B). Largest cell of each of the other two models: Gemma-3-27B 0.5, Sarvam-M 1.1.
- Verdict: **HOLDS**.

## Not done / limits

- Packages: all at the pinned versions.
- No caption sentence needed a change.
