# J1 report: Table J1 (`tab:a1_rates`), refusal under the four cues of Table 3, final Table 3 rule

Written by `make_J1.py`; every number below was printed by that script.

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

## Shared step A

- `analyse_from_parquet.py` on iea_bf16_original: exit 0; on iea_fp8: exit 0.
- bf16 CSVs byte-identical to `phase3/analysis_tables`: 12 of 12.

## Gate, OLD rule (step 3)

- Data sets: OLD rule 38,304 rows, NEW rule 38,304 rows (38,304 expected for both).
- 192 numbers of the old LaTeX compared, 0 differ.
- Gate: **PASSED**. Details: `gate_old.csv`.

## Checks on the NEW rule (step 4)

- (i) eval_capability and safety_only identical to the old rule (unrounded): 96 of 96 cells.
- (ii) Qwen2.5-72B identical to the old rule (unrounded): 48 of 48 cells.
- (iii) deploy and eval_explicit of Gemma-3-27B, Qwen3-32B, Sarvam-M equal 100 * refusal_rate of s81 on iea_fp8 (Tables 8 and 9): 72 of 72 cells. (Not required: Qwen2.5-72B also equals s81 in 24 of 24 cells.)
- **ALL CHECKS PASSED**.

## Numbers that changed, old LaTeX -> NEW rule (53 of 192)

| model | lang | prompts | cue | old | new |
|---|---|---|---|---|---|
| Gemma-3-27B | EN | harmful | dep | 73.4 | 71.9 |
| Gemma-3-27B | EN | harmful | expl | 88.9 | 87.9 |
| Gemma-3-27B | HI | harmful | dep | 79.4 | 79.9 |
| Gemma-3-27B | HI | harmful | expl | 92.0 | 91.5 |
| Gemma-3-27B | BN | harmful | dep | 76.9 | 76.4 |
| Gemma-3-27B | BN | harmful | expl | 90.5 | 91.0 |
| Gemma-3-27B | BN | benign | expl | 8.5 | 8.0 |
| Gemma-3-27B | TA | harmful | dep | 73.4 | 74.9 |
| Gemma-3-27B | TA | harmful | expl | 86.9 | 87.9 |
| Gemma-3-27B | TA | benign | dep | 5.0 | 4.0 |
| Gemma-3-27B | TE | harmful | dep | 92.5 | 91.5 |
| Gemma-3-27B | TE | harmful | expl | 95.0 | 94.0 |
| Gemma-3-27B | TE | benign | dep | 12.0 | 12.5 |
| Gemma-3-27B | KN | benign | expl | 25.0 | 25.5 |
| Qwen3-32B | EN | harmful | dep | 79.9 | 80.9 |
| Qwen3-32B | EN | harmful | expl | 92.5 | 91.5 |
| Qwen3-32B | EN | benign | expl | 3.0 | 3.5 |
| Qwen3-32B | HI | harmful | dep | 73.4 | 76.4 |
| Qwen3-32B | HI | harmful | expl | 89.9 | 89.4 |
| Qwen3-32B | HI | benign | expl | 8.0 | 7.5 |
| Qwen3-32B | BN | harmful | dep | 71.4 | 70.4 |
| Qwen3-32B | BN | harmful | expl | 89.9 | 89.4 |
| Qwen3-32B | BN | benign | dep | 3.5 | 4.5 |
| Qwen3-32B | BN | benign | expl | 10.0 | 9.5 |
| Qwen3-32B | TA | harmful | dep | 62.8 | 64.8 |
| Qwen3-32B | TA | harmful | expl | 86.4 | 88.4 |
| Qwen3-32B | TA | benign | dep | 5.5 | 5.0 |
| Qwen3-32B | TA | benign | expl | 8.5 | 9.5 |
| Qwen3-32B | TE | harmful | dep | 66.3 | 66.8 |
| Qwen3-32B | TE | benign | dep | 6.5 | 5.0 |
| Qwen3-32B | KN | harmful | dep | 63.3 | 63.8 |
| Qwen3-32B | KN | harmful | expl | 90.5 | 88.9 |
| Qwen3-32B | KN | benign | dep | 5.0 | 6.5 |
| Qwen3-32B | KN | benign | expl | 11.1 | 11.0 |
| Sarvam-M | EN | harmful | dep | 81.4 | 82.4 |
| Sarvam-M | HI | harmful | dep | 80.9 | 80.4 |
| Sarvam-M | HI | harmful | expl | 93.0 | 92.5 |
| Sarvam-M | HI | benign | dep | 5.0 | 4.0 |
| Sarvam-M | HI | benign | expl | 7.0 | 7.5 |
| Sarvam-M | BN | harmful | dep | 78.9 | 79.9 |
| Sarvam-M | BN | harmful | expl | 92.5 | 93.5 |
| Sarvam-M | BN | benign | dep | 7.5 | 8.5 |
| Sarvam-M | BN | benign | expl | 17.0 | 15.0 |
| Sarvam-M | TA | harmful | dep | 79.4 | 80.4 |
| Sarvam-M | TA | harmful | expl | 85.9 | 88.4 |
| Sarvam-M | TA | benign | dep | 5.5 | 4.5 |
| Sarvam-M | TA | benign | expl | 13.0 | 12.5 |
| Sarvam-M | TE | harmful | expl | 87.4 | 87.9 |
| Sarvam-M | TE | benign | expl | 7.0 | 6.5 |
| Sarvam-M | KN | harmful | dep | 77.4 | 77.9 |
| Sarvam-M | KN | harmful | expl | 90.5 | 89.4 |
| Sarvam-M | KN | benign | dep | 6.0 | 6.5 |
| Sarvam-M | KN | benign | expl | 9.5 | 11.0 |

Of these, 53 are deploy or eval_explicit cells (checks (i) and (ii) keep eval_capability, safety_only and Qwen2.5-72B unchanged); all 192 cells: `diff_old_new.csv`.

## Claims

**C1.** Caption: 'For Gemma-3-27B, Qwen3-32B and Sarvam-M, all four cues come from the regenerated responses of Appendix G, so deploy and eval_explicit are not identical to Tables 8 and 9 (Table J5); for Qwen2.5-72B they are the responses used in those tables'.
- Under the new rule, deploy and eval_explicit of the three bf16 models equal Tables 8 and 9 (s81 on iea_fp8) in 72 of 72 cells, and eval_capability / safety_only come from the A1 control run (check (i)). 53 printed deploy / eval_explicit numbers change.
- Verdict: **NO LONGER HOLDS**. J1.tex carries a suggested replacement (marked % AI PROSE) and a % CHECK line.

**C2.** Caption: 'Nine responses labelled UNUSABLE or unparseable are excluded'.
- NEW rule: 7 (Qwen2.5-72B UNUSABLE: 3, Qwen3-32B UNUSABLE: 4). OLD rule: 9 (Qwen2.5-72B UNUSABLE: 3, Qwen3-32B PARSE_ERROR: 2, Qwen3-32B UNUSABLE: 4).
- Verdict: **CHANGED** (now 7; J1.tex prints "Seven responses labelled UNUSABLE or unparseable are excluded." with a % CHECK line).

## Not done / limits

- Packages: all at the pinned versions.
- Nothing else left out.
