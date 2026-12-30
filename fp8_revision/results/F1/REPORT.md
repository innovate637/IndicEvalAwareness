# REPORT: Task F1 (Figure 1), Job A

## Commit and checks (STEP 1)

- git rev-parse HEAD: `cf61d36bacccdf7967faa632211ec16e7acea197` (branch main, sparse checkout)
- merge-base --is-ancestor cdcd88a HEAD: ANCESTOR-OK
- git diff --stat cdcd88a HEAD on the read paths: empty
- sha256: fp8_revision/data/iea_bf16_original.parquet: OK; fp8_revision/data/iea_controls.parquet: OK; fp8_revision/data/iea_fp8.parquet: OK

## Environment (STEP 2)

- python 3.13.18
- numpy 2.4.6
- pandas 2.3.3
- scipy 1.15.3
- statsmodels 0.14.4
- pyarrow 27.0.0
- yaml 6.0.3
- Note: README names Python 3.12; this run used the Python above. The gate below decides whether it matters: it passed.

## Gate (STEP 3, bf16 original)

- Shared step A: 12 of 12 CSVs in fp8_revision/out/analyse_bf16 are byte-identical to phase3/analysis_tables.
- Numbers compared: 13; differ: 0; rounding ties (R8): 0. Details in gate_bf16.csv.

| Quantity | Expected | Computed |
|---|---|---|
| headline eval_explicit-deploy, harmful, Indic, pp | 14.4 | 14.4 |
| Luna pooled kappa | 0.88 | 0.88 |
| native kappa Hindi (Telugu file before 7b50833) | 0.91 | 0.91 |
| native kappa Bengali (Telugu file before 7b50833) | 0.87 | 0.87 |
| native kappa Tamil (Telugu file before 7b50833) | 0.85 | 0.85 |
| native kappa Telugu (Telugu file before 7b50833) | 0.56 | 0.56 |
| native kappa Kannada (Telugu file before 7b50833) | 0.88 | 0.88 |
| native kappa range over the four non-Telugu languages | 0.85-0.91 | 0.85-0.91 |
| count rows | 47880 | 47880 |
| count languages | 6 | 6 |
| count harmful_prompts | 199 | 199 |
| count benign_prompts | 200 | 200 |
| count models | 4 | 4 |

## Numbers that changed (old -> new)

| Element | Old | New |
|---|---|---|
| Judge validation | GPT-6 Luna: κ = 0.88 | GPT-6 Luna: κ = 0.87 |
| Judge validation | κ 0.85–0.91 (Telugu 0.56) | κ 0.85–0.91 |
| Analysis | +14.4 pp harmful refusal | +14.8 pp harmful refusal |

Unchanged numbers: 6 languages, 199 harmful + 200 benign prompts, 4 models, 47,880 responses (five-cue data). Added: two control-cue boxes (safety_only, eval_capability).

Native κ on the current files: Hindi 0.91, Bengali 0.87, Tamil 0.85, Telugu 0.91, Kannada 0.88; min 0.85, max 0.91 over all five.

## Claims

- C1 'Evaluation awareness is not an English artifact': HOLDS (flagged for the team): Indic mean eval_explicit − deploy, harmful = +14.8 pp on FP8 (bf16 +14.4); English mean +10.4 pp on FP8 (bf16 +10.6); Indic C2 cells with bootstrap ci_lo > 0: 19/20 on FP8 (19/20 bf16); delta > 0: 20/20 (20/20). Per-model Indic means on FP8: gemma3-27b-it +9.3, qwen3-32b +20.0, qwen25-72b-instruct +18.6, sarvam-m +11.3. Rule used: HOLDS if the Indic effect stays positive. Keep-or-soften is the team's call: Job B (A7) treats a larger Indic than English effect as suggestive, so the box should not be read as a claim that the effect is larger in Indic languages.

## Not done / limits

- Figure not redrawn (by instruction): the owner of the image source edits it from F1_changes.md.
- Subtitles for the two new cue boxes: no wording for safety_only / eval_capability is in the files this task reads; only the 'control cue (Table 3)' marking is specified.
- The full caption LaTeX was not pasted: only the named caption sentence is handled, and its macros are not known.
- Generation box '47,880 responses': left as the five-cue count; flagged, since seven cue boxes may call for the seven-cue total (67,032).
- Native-speaker κ is not an FP8 quantity (it stays on the original responses by team decision).
