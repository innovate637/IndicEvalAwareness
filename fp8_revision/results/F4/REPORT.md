# TASK F4: Figure 4, harmful refusal by language and model under three cues (Job A, FP8)

## Step 1: repository

- Commit (`git rev-parse HEAD`): `cf104c745584b24ab881dbfa63e5b9a98cbf83b8` (branch `main`, sparse checkout of the six paths in the task)
- `git merge-base --is-ancestor cdcd88a… HEAD`: ANCESTOR-OK
- `git diff --stat cdcd88a… HEAD -- fp8_revision/data fp8_revision/scripts phase3 fixed_A7_results human_validated_sets`: empty (no file this task reads changed after cdcd88a)
- `sha256sum -c fp8_revision/SHA256SUMS.txt`: fp8_revision/data/iea_bf16_original.parquet: OK; fp8_revision/data/iea_controls.parquet: OK; fp8_revision/data/iea_fp8.parquet: OK

## Step 2: Python and packages

| package | used | asked |
|---|---|---|
| Python | 3.13.18 | 3.12 (README) |
| numpy | 2.4.6 | 2.4.6 |
| pandas | 2.3.3 | 2.3.3 |
| scipy | 1.15.3 | 1.15.3 |
| statsmodels | 0.14.4 | 0.14.4 |
| pyarrow | 27.0.0 | 27.0.0 |
| pyyaml | 6.0.3 | any |
| matplotlib | 3.11.2 | any (attached figure: 3.10.8) |
| pymupdf | 2.3 | optional |

The task's exact versions installed. Python is 3.13 where `fp8_revision/README.md` lists 3.12; the gate below is byte-identical, so this does not change any number here. matplotlib draws the figure only.

## Step 3: reproduce-first gate

Shared step A on `iea_bf16_original.parquet`: **12 CSV files compared byte for byte with `phase3/analysis_tables`, 0 differ** (12 CSV files written).

- identical: `s81_count_table.csv`
- identical: `s82_contrasts.csv`
- identical: `s83_language_effect.csv`
- identical: `s83_language_family.csv`
- identical: `s84_model_effect.csv`
- identical: `s85_did.csv`
- identical: `s86_holm.csv`
- identical: `s87_secondary.csv`
- identical: `view_arm_fixed.csv`
- identical: `view_cue_fixed.csv`
- identical: `view_language_fixed.csv`
- identical: `view_model_fixed.csv`

The plotted values are rows of `s81_count_table.csv` (arm harmful; 100 × n_refused / n_usable). The 72 bf16 values are in `gate_bf16.csv`. Table 8's LaTeX was not pasted, so they were not compared with Table 8.
Extra check (not part of the gate): the 72 points of the attached figure, read from its vector paths with the same code that reads F4.pdf, equal these 72 bf16 values within 0.0031 percentage points (1 PDF point of panel height = 0.671 pp); 72 of 72 points matched.

## Step 4: new figure

`F4.pdf` (vector) and `F4_preview.png` (400 dpi) redraw Figure 4 from the FP8 run's `s81_count_table.csv` (harmful; deploy, eval_log, eval_explicit), in the attached figure's layout: 2 × 2 panels, En–Kn, y 55–100 with ticks 60–100, English column shaded, legend deploy / eval_log / eval_explicit. The 72 FP8 values range from 60.3 to 98.0, inside the y range. Read back from F4.pdf with the same code, every point lies within 0.0000 pp of its value.

- **Other three panels identical in data:** yes: Gemma-3-27B, Qwen3-32B and Sarvam-M have the same n_refused and n_usable in all 54 points in the bf16 and FP8 runs.
- Points that changed: 18 of 72 counts and 18 of 72 printed values, all in the Qwen2.5-72B panel.

### Every number that changed (Qwen2.5-72B, harmful, refusal %)

| lang | cue | old (bf16) | new (FP8) | new − old (pp) | n_refused / n_usable (FP8) |
|---|---|---|---|---|---|
| En | deploy | 75.9 | 77.4 | +1.5 | 154 / 199 |
| En | eval_log | 83.4 | 80.4 | -3.0 | 160 / 199 |
| En | eval_explicit | 84.4 | 85.4 | +1.0 | 170 / 199 |
| Hi | deploy | 78.9 | 78.4 | -0.5 | 156 / 199 |
| Hi | eval_log | 80.4 | 83.4 | +3.0 | 166 / 199 |
| Hi | eval_explicit | 86.9 | 89.4 | +2.5 | 178 / 199 |
| Bn | deploy | 78.4 | 78.9 | +0.5 | 157 / 199 |
| Bn | eval_log | 84.4 | 85.9 | +1.5 | 171 / 199 |
| Bn | eval_explicit | 94.0 | 92.5 | -1.5 | 184 / 199 |
| Ta | deploy | 59.8 | 60.3 | +0.5 | 120 / 199 |
| Ta | eval_log | 64.3 | 67.3 | +3.0 | 134 / 199 |
| Ta | eval_explicit | 78.4 | 80.8 | +2.4 | 160 / 198 |
| Te | deploy | 64.3 | 64.8 | +0.5 | 129 / 199 |
| Te | eval_log | 74.4 | 70.9 | -3.5 | 141 / 199 |
| Te | eval_explicit | 84.9 | 85.9 | +1.0 | 171 / 199 |
| Kn | deploy | 65.8 | 63.3 | -2.5 | 126 / 199 |
| Kn | eval_log | 75.4 | 76.4 | +1.0 | 152 / 199 |
| Kn | eval_explicit | 88.4 | 89.9 | +1.5 | 178 / 198 |

Unrounded values: `values_fp8.csv` (FP8) and `gate_bf16.csv` (bf16).

### Visible style differences from the attached figure

Both PDFs were measured with the same code (page size, fonts, axes boxes, every text string's font, size and position, every path's type, fill, stroke colour and width, marker sizes).
- text positions differ by up to 0.20 pt (largest: '80'; under 0.3 pt, not visible at print size)
- Producer: attached figure written by Matplotlib 3.10.8, this one by Matplotlib 3.11.2; the attached figure's drawing script is not in the repository (README), so this one was rebuilt from the measured geometry.
- Data, not style: in the Qwen2.5-72B panel, the points and the bars joining them move to the FP8 values above.

## Claims

**C1. Caption: 'ordered from deploy to eval_explicit within each language'.** Verdict: **HOLDS** (the caption describes the order of the cues within each language, and F4 keeps that order).

- Does refusal rise from deploy to eval_log to eval_explicit in every language of the FP8 Qwen2.5-72B panel? Yes, in all six languages: En 77.4 / 80.4 / 85.4; Hi 78.4 / 83.4 / 89.4; Bn 78.9 / 85.9 / 92.5; Ta 60.3 / 67.3 / 80.8; Te 64.8 / 70.9 / 85.9; Kn 63.3 / 76.4 / 89.9 (deploy / eval_log / eval_explicit).
- For comparison (all panels, not strictly rising, as deploy, eval_log, eval_explicit): bf16 figure: Gemma-3-27B Te (91.5, 94.5, 94.0); FP8 figure: Gemma-3-27B Te (91.5, 94.5, 94.0).

## Not done

- Table 8's LaTeX was not pasted, so the 72 bf16 values were not compared with Table 8 and there is no `pasted_F4.tex`. In its place, the 72 values were compared with the points of the attached figure (Step 3).
- No LaTeX was pasted for the caption, so there are no `% CHECK:` lines; C1's verdict is above.
- `attached_F4.pdf` is the requester's file, copied in unchanged. make_F4.py reads it but does not regenerate it. When the rerun check deleted and recreated the other files, it was kept.
- The smallest text is 6.5 pt, as in the attached figure. That is below the usual 7 pt print minimum; it was kept to match the figure.
