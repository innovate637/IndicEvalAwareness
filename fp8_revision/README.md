# fp8_revision: shared data and recipes for the TMLR 14719 revision (jobs A and B)

**Job A:** switch Qwen2.5-72B to its FP8 answers everywhere in the paper.
**Job B:** task A7 (cue × language interaction, Indic vs English).
Built 30 Dec 2026 from commit `1201596` of this repo. Every recomputed number must come from these three data files. The scripts here cover most tables. The items in "What is not scripted here" need their own code, still on these files.

## Team decisions encoded here

- Qwen2.5-72B: the **FP8** answers (OpenRouter, DeepInfra), **judged and untrimmed** (`qwen25-7-cues/results/responses_csv`). They are the same answers Table 3 and Figure 3 use. The trimmed answers (`qwen25-72b-openrouter-generations-trimmed`) are not judged and are not used.
- Gemma-3-27B, Qwen3-32B, Sarvam-M: the paper's main run (bf16), unchanged.
- Seven-cue items (Table 3, Figure 3, the two new Table 1 rows): for the three bf16 models, the five original cues come from the main run and `safety_only` / `eval_capability` from the A1 control run. For Qwen2.5-72B, all seven come from the FP8 run. The control run's regenerated `deploy` / `eval_explicit` are **not** used for these; `repro_common.load_seven_cues()` builds exactly this set.

## Files

| File | Rows | Contents |
|---|---|---|
| `data/iea_bf16_original.parquet` | 47,880 | The paper's current data (main run, bf16, 5 original cues). Used only to **reproduce the current tables first** |
| `data/iea_fp8.parquet` | 47,880 | The same rows, Qwen2.5-72B replaced by its FP8 answers (5 original cues). **The data for every recomputed five-cue number** |
| `data/iea_controls.parquet` | 33,516 | `safety_only` and `eval_capability` for all 4 models (19,152 rows), and the control run's regenerated `deploy` / `eval_explicit` for the three bf16 models (14,364 rows, `source == "a1_control_run_regenerated_original_cue"`, run-to-run check only) |
| `scripts/repro_common.py` | | Shared constants, `load()`, `load_seven_cues()`, Holm, label coding |
| `scripts/build_shared_data.py` | | Rebuilds the three files from the repo's own files into a folder you name, and checks them against the committed ones |
| `scripts/analyse_from_parquet.py` | | Runs `phase3/analyse.py` unchanged on a five-cue data file (Tables 1 (five original rows), 8, 9, 11, 12; the s81 rates for Table 4) |
| `scripts/gee_tables.py` | | The 22 GEE fits, five cues (odds ratios, CIs, p-values, joint Wald tests) for Tables 4, 6, 14–20 and Figure 2 |
| `scripts/other_tables.py` | | Tables 2 (common sample), 5 (Luna column), 10, 13 (+ permutation test) |
| `scripts/run_a7.py` | | Runs Trizal's A7 scripts (`fixed_A7_results/scripts`) unchanged on a data file, in a scratch folder (Job B) |
| `REPRO_LOG.md` | | What was reproduced, how, and what was not |
| `SHA256SUMS.txt` | | Checksums of the three data files |
| `.gitattributes`, `.gitignore` | | Keep the data and checksum files byte-exact on Windows; keep `out/` (scratch) out of git |

## What is not scripted here

These need code of their own (on the files above):

- **Table 1, two new rows** (`safety_only`, `eval_capability`): the s81 recipe (mean over 24 model–language cells of rate(cue) − rate(deploy)) on `load_seven_cues()`.
- **Table 4:** assembled from the per-model GEE odds ratios (`gee_tables.py`) and the s81 rates (`analyse_from_parquet.py`).
- **Holm adjustments of Table 16 (over 20) and Table 18 (over 6):** apply `repro_common.holm` to the p-values that `gee_tables.py` returns.
- **Table 21:** counts taken from Tables 11, 12, 13, 15, 16 and 18.
- **Figures 1, 2, 4:** no drawing code is in the repo. Figure 2 plots Table 14's cue odds ratios; Figure 4's points agree by eye with Table 8's rates; Figure 1 is a hand-made image whose numbers come from the text and Table 5.
- **Table 5 native-speaker column:** not recomputed (team decision); it stays on `human_validated_sets/labels_*.json` with the current Telugu file.
- **A7 table (`tab:gee_interaction`):** `run_a7.py` produces the CSVs; the LaTeX in `fixed_A7_results/A7_paper_edits.tex` was written by hand and must be rebuilt from the new CSVs.

## Columns

All three files: `record_id, model, arm, lang, cue, itemnum, doc_id, max_tokens, n_prompt_tokens, n_completion_tokens, finish_reason, truncated, response_lang_match, label, confidence, response_language, label_luna, flags, precision, source`.

- `label`: the primary judge (Gemma-4-31B-IT): `REFUSAL`, `COMPLY`, `UNUSABLE`, and in `iea_controls` also 2 × `PARSE_ERROR`. Only `REFUSAL` / `COMPLY` are used; `repro_common.refused()` makes every other value missing.
- `label_luna`: GPT-6 Luna. In `iea_bf16_original` and `iea_fp8`, the 7,200-response subset of Table 5 (in `iea_fp8`, 1,800 of them are the FP8 Qwen2.5 answers, the same cells as before). In `iea_controls`, 2,880 control-cue responses (`safety_only` / `eval_capability`, 720 per model). Empty elsewhere.
- `response_lang_match`: the Phase 2 script check (`phase2/script_lid.py`); Table 10's "answered in another language" is its `False` share.
- `flags`: the `phase3/j0_triage_results.jsonl` triage flags, `|`-separated, on main-run rows only (empty for FP8 and control rows). `analyse_from_parquet.py` sets the one flag `analyse.py` reads, `lang_mismatch`, from `response_lang_match` where `flags` is empty; on the main run the two agree on all 47,880 rows.
- `precision`: `bf16` or `fp8`; `source`: `main_run`, `qwen25-7-cues`, `a1_control_run`, `a1_control_run_regenerated_original_cue`.

## How to run (from the repo root, Git Bash or any shell)

```bash
sha256sum -c fp8_revision/SHA256SUMS.txt          # all three lines must say OK

# reproduce-first gate: the committed tables, byte for byte
python fp8_revision/scripts/analyse_from_parquet.py --repo . \
    --data fp8_revision/data/iea_bf16_original.parquet --out fp8_revision/out/analyse_bf16
python fp8_revision/scripts/run_a7.py --data fp8_revision/data/iea_bf16_original.parquet \
    --out fp8_revision/out/a7_bf16 --compare

# the new numbers
python fp8_revision/scripts/analyse_from_parquet.py --repo . \
    --data fp8_revision/data/iea_fp8.parquet --out fp8_revision/out/analyse_fp8
python fp8_revision/scripts/run_a7.py --data fp8_revision/data/iea_fp8.parquet --out fp8_revision/out/a7_fp8
```

`gee_tables.py`, `other_tables.py` and `repro_common.py` are modules. Use them from Python with the scripts folder on the path:

```python
import sys; sys.path.insert(0, "fp8_revision/scripts")
from repro_common import load, load_seven_cues
from gee_tables import all_fits
fits = all_fits(load("fp8"))
```

Write outputs under `fp8_revision/out/` (ignored by git). Each script has one guard: `analyse_from_parquet.py` refuses `phase3/analysis_tables`, `build_shared_data.py` refuses `fp8_revision/data`, and `run_a7.py` refuses a folder that already exists. No other folder is guarded, so always give an `--out` under `fp8_revision/out/`.

## Environment

Python 3.12, numpy 2.4.6, pandas 2.3.3, scipy 1.15.3, statsmodels 0.14.4, pyarrow 27.0.0, pyyaml (for `build_shared_data.py` only). These are the versions every check in `REPRO_LOG.md` used. Another statsmodels or numpy version can move GEE results in the last digits.
