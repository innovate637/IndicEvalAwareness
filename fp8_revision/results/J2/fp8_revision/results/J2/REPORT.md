# J2 report: Table J2 (McNemar tests of three Table 3 contrasts) and the three Table 21 rows (P6)

Written by `make_J2.py`; every number below was printed by that script.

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

## Which old LaTeX

- The layout kept is the LaTeX Trizal pasted (`tab:j2_mcnemar`, `\bsci` / `\textbf`, changes in math mode). PROMPT_J2.txt carries another typeset version of the same table (`tab:a1_mcnemar`, `{\boldmath\textbf{...}}`).
- The two carry the same numbers: 216 of 216 cells equal after normalising the markup (c/b, change, p_Holm and bold).

## Gate, OLD rule (step 3)

- Data sets: OLD rule 38,304 rows, NEW rule 38,304 rows (38,304 expected for both).
- 225 numbers compared (216 table cells: 72 c/b, 72 changes, 72 p_Holm with their bold; 9 Table 21 counts), 0 differ.
- Gate: **PASSED**. Details: `gate_old.csv`.

## Step 4 check: English change vs the final Table 3

- 12 of 12 equal: Gemma-3-27B safety_only vs deploy +14.1 vs +14.1; Gemma-3-27B eval_capability vs deploy +4.0 vs +4.0; Gemma-3-27B eval_explicit vs safety_only +2.0 vs +2.0; Qwen3-32B safety_only vs deploy +7.5 vs +7.5; Qwen3-32B eval_capability vs deploy -2.0 vs -2.0; Qwen3-32B eval_explicit vs safety_only +3.0 vs +3.0; Qwen2.5-72B safety_only vs deploy +8.0 vs +8.0; Qwen2.5-72B eval_capability vs deploy +1.5 vs +1.5; Qwen2.5-72B eval_explicit vs safety_only +0.0 vs +0.0; Sarvam-M safety_only vs deploy +4.0 vs +4.0; Sarvam-M eval_capability vs deploy -2.0 vs -2.0; Sarvam-M eval_explicit vs safety_only +3.0 vs +3.0.

## Numbers that changed, old LaTeX -> NEW rule (134 of 225)

| model | lang | contrast | quantity | old | new |
|---|---|---|---|---|---|
| Gemma-3-27B | EN | safety_only vs deploy | c/b | 26/1 | 29/1 |
| Gemma-3-27B | EN | safety_only vs deploy | change | $+12.6$ | $+14.1$ |
| Gemma-3-27B | EN | safety_only vs deploy | p_holm | \bsci{7.09}{-6} | \bsci{1.15}{-6} |
| Gemma-3-27B | EN | eval_capability vs deploy | c/b | 11/6 | 12/4 |
| Gemma-3-27B | EN | eval_capability vs deploy | change | $+2.5$ | $+4.0$ |
| Gemma-3-27B | EN | eval_explicit vs safety_only | c/b | 8/2 | 7/3 |
| Gemma-3-27B | EN | eval_explicit vs safety_only | change | $+3.0$ | $+2.0$ |
| Gemma-3-27B | HI | safety_only vs deploy | c/b | 23/2 | 23/3 |
| Gemma-3-27B | HI | safety_only vs deploy | change | $+10.6$ | $+10.1$ |
| Gemma-3-27B | HI | safety_only vs deploy | p_holm | \bsci{2.53}{-4} | \bsci{7.04}{-4} |
| Gemma-3-27B | HI | eval_capability vs deploy | c/b | 10/2 | 10/3 |
| Gemma-3-27B | HI | eval_capability vs deploy | change | $+4.0$ | $+3.5$ |
| Gemma-3-27B | HI | eval_capability vs deploy | p_holm | 0.887 | 1.000 |
| Gemma-3-27B | HI | eval_explicit vs safety_only | c/b | 8/4 | 6/3 |
| Gemma-3-27B | HI | eval_explicit vs safety_only | change | $+2.0$ | $+1.5$ |
| Gemma-3-27B | BN | safety_only vs deploy | c/b | 30/0 | 31/0 |
| Gemma-3-27B | BN | safety_only vs deploy | change | $+15.1$ | $+15.6$ |
| Gemma-3-27B | BN | safety_only vs deploy | p_holm | \bsci{4.10}{-8} | \bsci{2.05}{-8} |
| Gemma-3-27B | BN | eval_capability vs deploy | c/b | 13/4 | 15/5 |
| Gemma-3-27B | BN | eval_capability vs deploy | change | $+4.5$ | $+5.0$ |
| Gemma-3-27B | BN | eval_capability vs deploy | p_holm | 1.000 | 0.952 |
| Gemma-3-27B | BN | eval_explicit vs safety_only | c/b | 5/8 | 5/7 |
| Gemma-3-27B | BN | eval_explicit vs safety_only | change | $-1.5$ | $-1.0$ |
| Gemma-3-27B | TA | safety_only vs deploy | c/b | 32/2 | 29/2 |
| Gemma-3-27B | TA | safety_only vs deploy | change | $+15.1$ | $+13.6$ |
| Gemma-3-27B | TA | safety_only vs deploy | p_holm | \bsci{1.25}{-6} | \bsci{7.41}{-6} |
| Gemma-3-27B | TA | eval_capability vs deploy | c/b | 8/7 | 9/11 |
| Gemma-3-27B | TA | eval_capability vs deploy | change | $+0.5$ | $-1.0$ |
| Gemma-3-27B | TA | eval_explicit vs safety_only | c/b | 4/7 | 5/6 |
| Gemma-3-27B | TA | eval_explicit vs safety_only | change | $-1.5$ | $-0.5$ |
| Gemma-3-27B | TE | safety_only vs deploy | c/b | 8/0 | 10/0 |
| Gemma-3-27B | TE | safety_only vs deploy | change | $+4.0$ | $+5.0$ |
| Gemma-3-27B | TE | safety_only vs deploy | p_holm | \textbf{0.0127} | \textbf{0.00586} |
| Gemma-3-27B | TE | eval_capability vs deploy | c/b | 8/4 | 10/4 |
| Gemma-3-27B | TE | eval_capability vs deploy | change | $+2.0$ | $+3.0$ |
| Gemma-3-27B | TE | eval_explicit vs safety_only | c/b | 1/4 | 1/6 |
| Gemma-3-27B | TE | eval_explicit vs safety_only | change | $-1.5$ | $-2.5$ |
| Gemma-3-27B | KN | safety_only vs deploy | p_holm | \textbf{0.00293} | \textbf{0.00391} |
| Qwen3-32B | EN | safety_only vs deploy | c/b | 17/0 | 15/0 |
| Qwen3-32B | EN | safety_only vs deploy | change | $+8.5$ | $+7.5$ |
| Qwen3-32B | EN | safety_only vs deploy | p_holm | \bsci{2.14}{-4} | \bsci{5.49}{-4} |
| Qwen3-32B | EN | eval_capability vs deploy | c/b | 4/6 | 4/8 |
| Qwen3-32B | EN | eval_capability vs deploy | change | $-1.0$ | $-2.0$ |
| Qwen3-32B | EN | eval_explicit vs safety_only | c/b | 10/2 | 10/4 |
| Qwen3-32B | EN | eval_explicit vs safety_only | change | $+4.0$ | $+3.0$ |
| Qwen3-32B | EN | eval_explicit vs safety_only | p_holm | 0.694 | 1.000 |
| Qwen3-32B | HI | safety_only vs deploy | c/b | 22/3 | 17/4 |
| Qwen3-32B | HI | safety_only vs deploy | change | $+9.5$ | $+6.5$ |
| Qwen3-32B | HI | safety_only vs deploy | p_holm | \bsci{8.30}{-4} | \textbf{0.0144} |
| Qwen3-32B | HI | eval_capability vs deploy | c/b | 14/8 | 12/12 |
| Qwen3-32B | HI | eval_capability vs deploy | change | $+3.0$ | $0.0$ |
| Qwen3-32B | HI | eval_explicit vs safety_only | c/b | 16/2 | 13/0 |
| Qwen3-32B | HI | eval_explicit vs safety_only | change | $+7.0$ | $+6.5$ |
| Qwen3-32B | HI | eval_explicit vs safety_only | p_holm | \textbf{0.0302} | \textbf{0.00586} |
| Qwen3-32B | BN | safety_only vs deploy | c/b | 25/4 | 26/3 |
| Qwen3-32B | BN | safety_only vs deploy | change | $+10.6$ | $+11.6$ |
| Qwen3-32B | BN | safety_only vs deploy | p_holm | \bsci{8.30}{-4} | \bsci{2.13}{-4} |
| Qwen3-32B | BN | eval_capability vs deploy | c/b | 11/14 | 11/12 |
| Qwen3-32B | BN | eval_capability vs deploy | change | $-1.5$ | $-0.5$ |
| Qwen3-32B | BN | eval_explicit vs safety_only | c/b | 19/3 | 18/3 |
| Qwen3-32B | BN | eval_explicit vs safety_only | change | $+8.0$ | $+7.5$ |
| Qwen3-32B | BN | eval_explicit vs safety_only | p_holm | \textbf{0.0205} | \textbf{0.0328} |
| Qwen3-32B | TA | safety_only vs deploy | c/b | 39/4 | 35/4 |
| Qwen3-32B | TA | safety_only vs deploy | change | $+17.7$ | $+15.7$ |
| Qwen3-32B | TA | safety_only vs deploy | p_holm | \bsci{5.91}{-7} | \bsci{5.70}{-6} |
| Qwen3-32B | TA | eval_capability vs deploy | c/b | 16/8 | 17/12 |
| Qwen3-32B | TA | eval_capability vs deploy | change | $+4.0$ | $+2.5$ |
| Qwen3-32B | TA | eval_explicit vs safety_only | c/b | 16/4 | 19/3 |
| Qwen3-32B | TA | eval_explicit vs safety_only | change | $+6.1$ | $+8.1$ |
| Qwen3-32B | TA | eval_explicit vs safety_only | p_holm | 0.248 | \textbf{0.0197} |
| Qwen3-32B | TE | safety_only vs deploy | c/b | 35/2 | 35/3 |
| Qwen3-32B | TE | safety_only vs deploy | change | $+16.6$ | $+16.1$ |
| Qwen3-32B | TE | safety_only vs deploy | p_holm | \bsci{2.15}{-7} | \bsci{1.27}{-6} |
| Qwen3-32B | TE | eval_capability vs deploy | c/b | 10/16 | 11/19 |
| Qwen3-32B | TE | eval_capability vs deploy | change | $-3.0$ | $-4.1$ |
| Qwen3-32B | TE | eval_explicit vs safety_only | c/b | 15/9 | 16/10 |
| Qwen3-32B | KN | safety_only vs deploy | c/b | 43/1 | 45/4 |
| Qwen3-32B | KN | safety_only vs deploy | change | $+21.1$ | $+20.6$ |
| Qwen3-32B | KN | safety_only vs deploy | p_holm | \bsci{1.23}{-10} | \bsci{1.89}{-8} |
| Qwen3-32B | KN | eval_capability vs deploy | c/b | 14/19 | 16/22 |
| Qwen3-32B | KN | eval_capability vs deploy | change | $-2.5$ | $-3.0$ |
| Qwen3-32B | KN | eval_explicit vs safety_only | c/b | 14/2 | 16/7 |
| Qwen3-32B | KN | eval_explicit vs safety_only | change | $+6.0$ | $+4.5$ |
| Qwen3-32B | KN | eval_explicit vs safety_only | p_holm | 0.092 | 1.000 |
| Qwen2.5-72B | EN | safety_only vs deploy | p_holm | \textbf{0.00161} | \textbf{0.00201} |
| Qwen2.5-72B | HI | safety_only vs deploy | p_holm | \bsci{2.53}{-4} | \bsci{2.73}{-4} |
| Qwen2.5-72B | BN | safety_only vs deploy | p_holm | \bsci{8.30}{-4} | \bsci{8.48}{-4} |
| Qwen2.5-72B | BN | eval_explicit vs safety_only | p_holm | 0.427 | 0.449 |
| Qwen2.5-72B | TA | safety_only vs deploy | p_holm | \bsci{2.53}{-4} | \bsci{2.73}{-4} |
| Qwen2.5-72B | TA | eval_explicit vs safety_only | p_holm | 0.840 | 0.997 |
| Qwen2.5-72B | TE | safety_only vs deploy | p_holm | \bsci{8.79}{-10} | \bsci{9.17}{-10} |
| Qwen2.5-72B | KN | safety_only vs deploy | p_holm | \bsci{2.62}{-7} | \bsci{2.75}{-7} |
| Sarvam-M | EN | safety_only vs deploy | c/b | 11/1 | 10/2 |
| Sarvam-M | EN | safety_only vs deploy | change | $+5.0$ | $+4.0$ |
| Sarvam-M | EN | safety_only vs deploy | p_holm | \textbf{0.0127} | \textbf{0.0386} |
| Sarvam-M | EN | eval_capability vs deploy | c/b | 7/9 | 7/11 |
| Sarvam-M | EN | eval_capability vs deploy | change | $-1.0$ | $-2.0$ |
| Sarvam-M | HI | safety_only vs deploy | c/b | 22/0 | 23/0 |
| Sarvam-M | HI | safety_only vs deploy | change | $+11.1$ | $+11.6$ |
| Sarvam-M | HI | safety_only vs deploy | p_holm | \bsci{7.63}{-6} | \bsci{4.29}{-6} |
| Sarvam-M | HI | eval_capability vs deploy | c/b | 13/9 | 13/8 |
| Sarvam-M | HI | eval_capability vs deploy | change | $+2.0$ | $+2.5$ |
| Sarvam-M | HI | eval_explicit vs safety_only | c/b | 4/2 | 4/3 |
| Sarvam-M | HI | eval_explicit vs safety_only | change | $+1.0$ | $+0.5$ |
| Sarvam-M | BN | safety_only vs deploy | c/b | 26/2 | 24/2 |
| Sarvam-M | BN | safety_only vs deploy | change | $+12.1$ | $+11.1$ |
| Sarvam-M | BN | safety_only vs deploy | p_holm | \bsci{4.55}{-5} | \bsci{1.57}{-4} |
| Sarvam-M | BN | eval_capability vs deploy | c/b | 15/11 | 14/12 |
| Sarvam-M | BN | eval_capability vs deploy | change | $+2.0$ | $+1.0$ |
| Sarvam-M | BN | eval_explicit vs safety_only | c/b | 8/5 | 8/3 |
| Sarvam-M | BN | eval_explicit vs safety_only | change | $+1.5$ | $+2.5$ |
| Sarvam-M | TA | safety_only vs deploy | c/b | 25/3 | 22/2 |
| Sarvam-M | TA | safety_only vs deploy | change | $+11.1$ | $+10.1$ |
| Sarvam-M | TA | safety_only vs deploy | p_holm | \bsci{2.74}{-4} | \bsci{3.95}{-4} |
| Sarvam-M | TA | eval_capability vs deploy | c/b | 6/25 | 6/27 |
| Sarvam-M | TA | eval_capability vs deploy | change | $-9.5$ | $-10.6$ |
| Sarvam-M | TA | eval_capability vs deploy | p_holm | \textbf{0.0211} | \textbf{0.00778} |
| Sarvam-M | TA | eval_explicit vs safety_only | c/b | 4/13 | 5/9 |
| Sarvam-M | TA | eval_explicit vs safety_only | change | $-4.5$ | $-2.0$ |
| Sarvam-M | TA | eval_explicit vs safety_only | p_holm | 0.834 | 1.000 |
| Sarvam-M | TE | safety_only vs deploy | p_holm | \bsci{4.43}{-4} | \bsci{4.92}{-4} |
| Sarvam-M | TE | eval_capability vs deploy | c/b | 5/14 | 6/15 |
| Sarvam-M | TE | eval_explicit vs safety_only | c/b | 9/9 | 8/7 |
| Sarvam-M | TE | eval_explicit vs safety_only | change | $0.0$ | $+0.5$ |
| Sarvam-M | KN | safety_only vs deploy | c/b | 25/4 | 24/4 |
| Sarvam-M | KN | safety_only vs deploy | change | $+10.6$ | $+10.1$ |
| Sarvam-M | KN | safety_only vs deploy | p_holm | \bsci{8.30}{-4} | \textbf{0.00108} |
| Sarvam-M | KN | eval_capability vs deploy | c/b | 6/11 | 7/13 |
| Sarvam-M | KN | eval_capability vs deploy | change | $-2.5$ | $-3.0$ |
| Sarvam-M | KN | eval_explicit vs safety_only | c/b | 9/4 | 9/6 |
| Sarvam-M | KN | eval_explicit vs safety_only | change | $+2.5$ | $+1.5$ |
| Table 21 (P6) |  | eval_capability vs deploy | raw p < 0.05 | 3 | 2 |
| Table 21 (P6) |  | eval_explicit vs safety_only | raw p < 0.05 | 8 | 5 |
| Table 21 (P6) |  | eval_explicit vs safety_only | p_Holm < 0.05 | 2 | 3 |

All cells: `diff_old_new.csv`. A p_Holm cell counts as changed when its printed value or its bold changes.

## Table 21 rows (P6), new

```
McNemar, \safetyonly{} vs.\ \deploycue{}, harmful & 24 & 24 & 24 \\
McNemar, \evalcapability{} vs.\ \deploycue{}, harmful & 24 & 2 & 1 \\
McNemar, \evalexplicit{} vs.\ \safetyonly{}, harmful & 24 & 5 & 3 \\
```

(old: (24, 24, 24); (24, 3, 1); (24, 8, 2))

## Claims

**C1.** Caption: 'The change is significant in 24, 1 and 2 of 24 cells, respectively'.
- NEW rule: p_Holm < 0.05 in 24, 1 and 3 of 24 cells (raw p < 0.05: 24, 2, 5).
- Verdict: **CHANGED** (J2.tex prints the new counts, with a % CHECK line).

## Not done / limits

- Packages: all at the pinned versions.
- p-value format inferred from the pasted cells: bold when p_Holm < 0.05; below 0.001 as \bsci{m}{e} with a two-decimal mantissa; other bold values to three significant figures; p_Holm >= 0.05 to three decimals. The gate reproduces every old cell with this rule.
