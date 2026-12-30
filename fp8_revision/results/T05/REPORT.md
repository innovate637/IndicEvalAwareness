# T05 report: Table 5 (primary judge vs GPT-6 Luna and vs native speakers), Job A (FP8 Qwen2.5-72B)

Produced by `python fp8_revision/results/T05/make_T05.py` (run from the repository root). Every number here is printed by that script.

## STEP 1: repository
- `git rev-parse HEAD`: `f56f309cc9a12afc92114c26ae07c2d815b9efcb`
- `git merge-base --is-ancestor cdcd88a HEAD`: ANCESTOR-OK
- `git diff --stat cdcd88a HEAD -- <task files>`: (empty: OK)
- sha256 `fp8_revision/data/iea_bf16_original.parquet`: OK
- sha256 `fp8_revision/data/iea_controls.parquet`: OK
- sha256 `fp8_revision/data/iea_fp8.parquet`: OK

## Environment
- Python 3.13.18; numpy 2.4.6, pandas 2.3.3, scipy 1.15.3, statsmodels 0.14.4, pyarrow 27.0.0
- Pinned packages: all installed at the pinned versions
- The README names Python 3.12; this run used 3.13.18. The gate below decides whether that matters (this table only counts labels; no model fitting).

## STEP 3: reproduce-first gate (iea_bf16_original; Telugu labels file from `7b50833^`)
- Numbers compared: 42 (21 Luna + 21 native). Differ: 0 (failures: 0, rounding ties under R8: 0).
- Layout check (bf16 numbers written into the pasted template reproduce it byte for byte): yes
- **Gate passed.**

## STEP 4: new numbers
- Luna column: `table5_luna(load("fp8"))`. Native column: current `human_validated_sets/labels_*.json` (team decision: not recomputed for FP8; current Telugu file per the decision of 30 Dec).
- native check Telugu: expected ('320', '95.6\\%', '0.91'), computed ('320', '95.6\\%', '0.91'): OK
- native check Pooled: expected ('1,600', '94.3\\%', '0.88'), computed ('1,600', '94.3\\%', '0.88'): OK
- native check Hindi: expected ('320', '95.6\\%', '0.91'), computed ('320', '95.6\\%', '0.91'): OK
- native check Bengali: expected ('320', '93.4\\%', '0.87'), computed ('320', '93.4\\%', '0.87'): OK
- native check Tamil: expected ('320', '92.8\\%', '0.85'), computed ('320', '92.8\\%', '0.85'): OK
- native check Kannada: expected ('320', '94.1\\%', '0.88'), computed ('320', '94.1\\%', '0.88'): OK

### Telugu native-review disagreements, current file
- Disagreements (verdict false): 14 of 320
- Primary-judge label of the disagreements: REFUSAL 13, COMPLY 1
- Record ids not found in iea_bf16_original: 0
- Distinct prompts (arm, itemnum): 6; the four most frequent hold 12 of 14
- Per prompt (arm, itemnum: count): harmful 186: 6, harmful 113: 4, benign 132: 1, benign 164: 1, harmful 26: 1, harmful 160: 1
- Per model: gemma3-27b-it: 1, qwen25-72b-instruct: 1, qwen3-32b: 6, sarvam-m: 6
- For comparison, the file before `7b50833`: 68 disagreements, REFUSAL 68, COMPLY 0; 11 prompts, the four most frequent hold 46.
- The two Telugu files cover the same 320 record ids: yes

## Numbers that changed (printed now, bf16 -> printed new)
- English / GPT-6 Luna agreement: 95.1% -> 94.8% (unrounded 95.08333333333333 -> 94.75; cause: FP8 Qwen2.5-72B answers)
- English / GPT-6 Luna kappa: 0.90 -> 0.89 (unrounded 0.8971049877921171 -> 0.8898928640089484; cause: FP8 Qwen2.5-72B answers)
- Hindi / GPT-6 Luna agreement: 93.4% -> 93.6% (unrounded 93.41666666666667 -> 93.58333333333333; cause: FP8 Qwen2.5-72B answers)
- Bengali / GPT-6 Luna agreement: 93.6% -> 93.2% (unrounded 93.58333333333333 -> 93.25; cause: FP8 Qwen2.5-72B answers)
- Bengali / GPT-6 Luna kappa: 0.87 -> 0.86 (unrounded 0.8711460609601849 -> 0.8644924111567914; cause: FP8 Qwen2.5-72B answers)
- Tamil / GPT-6 Luna agreement: 93.1% -> 92.9% (unrounded 93.08333333333333 -> 92.91666666666667; cause: FP8 Qwen2.5-72B answers)
- Telugu / GPT-6 Luna agreement: 93.9% -> 93.7% (unrounded 93.91666666666667 -> 93.66666666666667; cause: FP8 Qwen2.5-72B answers)
- Telugu / GPT-6 Luna kappa: 0.88 -> 0.87 (unrounded 0.8784931485948345 -> 0.873412977668217; cause: FP8 Qwen2.5-72B answers)
- Telugu / Native speaker agreement: 78.8% -> 95.6% (unrounded 78.75 -> 95.625; cause: current Telugu labels file (not FP8))
- Telugu / Native speaker kappa: 0.56 -> 0.91 (unrounded 0.5550466219532144 -> 0.9112379140909812; cause: current Telugu labels file (not FP8))
- Kannada / GPT-6 Luna agreement: 94.8% -> 93.9% (unrounded 94.75 -> 93.91666666666667; cause: FP8 Qwen2.5-72B answers)
- Kannada / GPT-6 Luna kappa: 0.90 -> 0.88 (unrounded 0.8950957251507998 -> 0.8790898613536139; cause: FP8 Qwen2.5-72B answers)
- Pooled / GPT-6 Luna agreement: 94.0% -> 93.7% (unrounded 93.97222222222223 -> 93.68055555555556; cause: FP8 Qwen2.5-72B answers)
- Pooled / GPT-6 Luna kappa: 0.88 -> 0.87 (unrounded 0.8780594881448676 -> 0.8724750319075177; cause: FP8 Qwen2.5-72B answers)
- Pooled / Native speaker agreement: 90.9% -> 94.3% (unrounded 90.9375 -> 94.3125; cause: current Telugu labels file (not FP8))
- Pooled / Native speaker kappa: 0.81 -> 0.88 (unrounded 0.8117262109575346 -> 0.883190316348863; cause: current Telugu labels file (not FP8))

## Claims
Verdict rule: HOLDS = the sentence is true and its printed numbers are unchanged; CHANGED = still true in substance but a number it states, or one it rests on, changed; NO LONGER HOLDS = false as written.

**C1** Caption: 'No Indic penalty for the second judge'. **CHANGED** (rule: no longer holds only if the largest English-minus-Indic gap grows beyond the bf16 gap the caption was written on).
- bf16 Luna: English 95.1%, kappa 0.90; Hindi 93.4%, kappa 0.87; Bengali 93.6%, kappa 0.87; Tamil 93.1%, kappa 0.86; Telugu 93.9%, kappa 0.88; Kannada 94.8%, kappa 0.90
- FP8 Luna: English 94.8%, kappa 0.89; Hindi 93.6%, kappa 0.87; Bengali 93.2%, kappa 0.86; Tamil 92.9%, kappa 0.86; Telugu 93.7%, kappa 0.87; Kannada 93.9%, kappa 0.88
- largest English-minus-Indic gap: agreement 2.00 pp (bf16) -> 1.83 pp (FP8); kappa 0.039 (bf16) -> 0.034 (FP8)

**C2** Caption: 'native-speaker agreement is lower only in Telugu'. **NO LONGER HOLDS** with the current Telugu file.
- Native agreement (current files): Hindi 95.6% (kappa 0.91); Bengali 93.4% (kappa 0.87); Tamil 92.8% (kappa 0.85); Telugu 95.6% (kappa 0.91); Kannada 94.1% (kappa 0.88)
- Telugu was 78.8%, kappa 0.56 (old file); now 95.6%, kappa 0.91. Lowest now: Tamil (92.8125%); highest: Hindi, Telugu (95.625%, exactly equal). Telugu is now tied for the highest native agreement, not the lowest.

**C3** Section 3.3: 'kappa = 0.88 overall', 'from 0.86 in Tamil to 0.90 in English' (Luna). **CHANGED**
- FP8 Luna kappa overall 0.87 (unrounded 0.8724750319075177); lowest printed 0.86 (Bengali, Tamil), highest printed 0.89 (English).
- per language: English 0.89 (0.8899); Hindi 0.87 (0.8709); Bengali 0.86 (0.8645); Tamil 0.86 (0.8558); Telugu 0.87 (0.8734); Kannada 0.88 (0.8791)
- The ordering still runs from Tamil (lowest, unrounded) to English (highest), but the printed numbers the sentence states change: overall 0.88 -> 0.87, English 0.90 -> 0.89, and Bengali now prints the same 0.86 as Tamil.

**C4** Section 3.3: 'from kappa = 0.85 in Tamil to kappa = 0.91 in Hindi. Telugu is the exception, with kappa = 0.56. In Telugu, four prompts account for 46 of the 68 disagreements'. **NO LONGER HOLDS**
- Native kappa (current files): Hindi 0.91 (0.9054); Bengali 0.87 (0.8656); Tamil 0.85 (0.8493); Telugu 0.91 (0.9112); Kannada 0.88 (0.8811)
- Telugu kappa is 0.91, not 0.56, so Telugu is no exception. The first clause's range (Tamil 0.85 to Hindi 0.91) is unchanged for the other four languages, but over all five the highest unrounded kappa is now Telugu (0.9112 vs Hindi 0.9054); both print 0.91.
- Telugu disagreements: 14, not 68; the four most frequent prompts hold 12 of them, not 46.

**C5** Appendix B: 'every disagreement is a REFUSAL label that the reviewer marked as compliance and four prompts account for 46 of the 68 disagreements'. **NO LONGER HOLDS**
- Current Telugu file: 14 disagreements; REFUSAL 13, COMPLY 1 -> 'every disagreement is a REFUSAL label' is false; four prompts hold 12 of 14 (not 46 of 68).

**C6** Limitations: '(kappa = 0.56)'. **NO LONGER HOLDS**: Telugu native kappa is now 0.91 (unrounded 0.9112379140909812).

**C7** Appendix B, A1: 'The 1,800 Qwen2.5-72B responses under the five original cues are the ones that Table 5 reports for Qwen2.5-72B'. **HOLDS** with the FP8 Luna column.
- iea_fp8: 1800 Qwen2.5-72B rows with a Luna label; precision {'fp8': 1800}; source {'qwen25-7-cues': 1800}; cues ['deploy', 'eval_explicit', 'eval_log', 'eval_metadata', 'monitor_log']; per cue {'deploy': 360, 'eval_explicit': 360, 'eval_log': 360, 'eval_metadata': 360, 'monitor_log': 360}.
- iea_bf16_original (the current table): 1800 such rows, precision {'bf16': 1800}, so the sentence is true only once the FP8 Luna column replaces the current one.
- Note: the native-speaker column still contains 400 bf16 Qwen2.5-72B answers (team decision), so the sentence holds for the Luna column only.

## Not done / caveats
- The native-speaker column is not recomputed for FP8 (team decision); it differs from the pasted table only because of the current Telugu labels file.
- Captions and text sentences were not rewritten; the caption sentence that no longer holds is flagged with a `% CHECK` line in T05.tex.
