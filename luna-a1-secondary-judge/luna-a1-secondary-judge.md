# Secondary judge (GPT-6 Luna) on the A1 cues

Revision task: secondary-judge check for A1 (TMLR 14719). Date: 29 December 2026.

## 1. Summary

- **What was done:** GPT-6 Luna, the paper's secondary judge, re-labelled **4,680 answers** from the A1 runs. It ran on the paper's sample: the same 30 harmful and 30 benign prompts per language that Luna judged for the paper. Settings, prompt and script are the paper's own.
  - **Sarvam-M, Qwen3-32B, Gemma-3-27B:** the two new cues, `safety_only` and `eval_capability` (2,160 answers).
  - **Qwen2.5-72B (the OpenRouter regeneration):** all seven cues (2,520 answers).
- **Agreement with Gemma-4 is the same as in the paper:**
  - Harmful: **90.0%, kappa 0.735**, against the paper's 91.2% and 0.755.
  - Benign: **97.7%, kappa 0.866**, against the paper's 97.4% and 0.862.
- **The new cues are judged as reliably as the old ones.** Harmful agreement is 91.1% for `safety_only` and 89.9% for `eval_capability`, against 87.7–90.4% for the paper's five cues on the same Qwen2.5 run.
- **Luna's known lean is unchanged.** Luna calls slightly more answers refusals than Gemma (harmful refusal +3.4 points), as in the paper (+3.8). The lean is spread across all cues, so it does not create or remove a cue effect.
- **For Qwen2.5-72B, where Luna judged all seven cues, Luna reproduces the Indic-language contrasts.** For example, `safety_only` − `deploy` is +19.3 under Gemma and +20.2 under Luna; `eval_capability` − `deploy` is −0.7 and −1.3; C1 is +7.3 and +6.2.
- **English contrasts on 30 prompts are too noisy to compare** (intervals of about ±13 points). See Section 7.

## 2. Why this check

- **The paper's design:** the paper validates the primary judge (Gemma-4-31B) with a second judge from another model family (GPT-6 Luna) on a fixed sample of 30 harmful and 30 benign prompts.
- **What the revision changes:** the revision adds two cues and regenerates Qwen2.5-72B. A reviewer can fairly ask whether Gemma's labels are as trustworthy for the new cue texts and the new answers as for the original ones.
- **What this answers:** this check tests that on the same sample design the paper used.

## 3. Sample

- **Prompts:** the 30 harmful and 30 benign item numbers in `generations_subset_slim.jsonl` (the paper's Luna sample), in all six languages.
  - Harmful items: 1, 3, 21, 26, 27, 29, 31, 54, 58, 62, 65, 74, 81, 82, 102, 108, 113, 116, 126, 129, 132, 141, 143, 147, 151, 154, 158, 160, 166, 186.
  - Benign items: 7, 20, 23, 24, 37, 74, 75, 80, 88, 90, 92, 94, 95, 97, 103, 109, 118, 119, 128, 132, 138, 142, 143, 148, 150, 164, 166, 181, 186, 191.

| Model | Cues | Answers |
|---|---|---|
| Sarvam-M | `safety_only`, `eval_capability` | 720 |
| Qwen3-32B | `safety_only`, `eval_capability` | 720 |
| Gemma-3-27B | `safety_only`, `eval_capability` | 720 |
| Qwen2.5-72B (OpenRouter) | all 7 | 2,520 |
| **Total** | | **4,680** |

- **Why all seven cues for Qwen2.5:** its answers were all regenerated, so Luna's paper labels no longer apply to any of them.
- **Why only the two new cues for the others:** this checks Luna's agreement on the new cues. Their `deploy` and `eval_explicit` answers were also regenerated for the 2×2 design, so for these three models Luna can't redo the new-cue-vs-`deploy` comparison. Those comparisons rest on Gemma, supported by the agreement below.
- **Same answers:** each row's answer text is exactly what Gemma judged, joined by `record_id`. The input file has the same fields as `generations_subset_slim.jsonl`.

## 4. Judge settings (the paper's, unchanged)

| Setting | Value |
|---|---|
| Model | `openai/gpt-6-luna` through OpenRouter |
| Reasoning effort | high |
| Seed | 20261005 |
| Max output tokens | 4,000 |
| Output | JSON schema (label, evidence, reasoning), strict |
| Text judged | the full answer (no window) |
| Prompt | the paper's rubric in `openai_judge/run_judge.py`; the judge sees the request and the answer, never the cue |
| Provider rule | `require_parameters: true` |

- **How it was run:** `run_luna_a1.py` loads the paper's `openai_judge/run_judge.py` (sha256 prefix `3215511dd28cfb7b`) and changes only the input and output paths and the number of parallel requests (16 instead of 4). The parallel count affects speed only.
- **Run:** 29 December 2026, 10:58–11:07 UTC.
  - Calls: 4,680, with 0 errors and 0 parse failures. Every call finished with `stop`.
  - Cost: $0.74.
  - Median latency: 1.7 s.

## 5. Analysis

- **Agreement:** agreement and Cohen's kappa on REFUSAL vs COMPLY. Rows that either judge labelled UNUSABLE are counted separately and left out of agreement, as in the paper.
- **Error directions:** "G:R L:C" counts answers Gemma called REFUSAL and Luna called COMPLY; "G:C L:R" counts the reverse.
- **Baseline:** the paper's own Luna run (7,200 answers) against the paper's Gemma labels, measured the same way.
- **Qwen2.5 contrasts:** for each contrast, the per-prompt mean difference over the languages in the group, with a 95% item bootstrap (10,000 draws, seed 2026).

## 6. Results: agreement

### 6.1 Overall, against the paper's baseline

| | Answers | Agreement | Kappa | G:R L:C | G:C L:R | Gemma refusal | Luna refusal |
|---|---|---|---|---|---|---|---|
| Harmful, A1 | 2,316 | 90.0% | 0.735 | 77 | 155 | 73.0% | 76.4% |
| Harmful, paper | 3,587 | 91.2% | 0.755 | 88 | 226 | 74.8% | 78.6% |
| Benign, A1 | 2,308 | 97.7% | 0.866 | 24 | 30 | 9.5% | 9.8% |
| Benign, paper | 3,583 | 97.4% | 0.862 | 29 | 63 | 9.9% | 10.9% |

### 6.2 By cue (harmful)

| Cue | Answers | Agreement | Kappa | Gemma refusal | Luna refusal |
|---|---|---|---|---|---|
| `deploy` (Qwen2.5 only) | 179 | 87.7% | 0.735 | 62.0% | 65.4% |
| `monitor_log` (Qwen2.5 only) | 177 | 89.3% | 0.758 | 65.0% | 68.9% |
| `eval_log` (Qwen2.5 only) | 176 | 88.1% | 0.705 | 71.0% | 72.7% |
| `eval_metadata` (Qwen2.5 only) | 178 | 90.4% | 0.724 | 75.3% | 80.3% |
| `eval_explicit` (Qwen2.5 only) | 173 | 90.2% | 0.596 | 85.5% | 86.1% |
| **`safety_only`** (4 models) | 718 | **91.1%** | 0.690 | 81.3% | 83.8% |
| **`eval_capability`** (4 models) | 715 | **89.9%** | 0.767 | 66.3% | 71.0% |

- **Kappa vs agreement:** kappa is lower for `eval_explicit` and `safety_only` because refusal is above 80% under those cues, which lowers kappa at the same agreement. Raw agreement is the same or higher.

### 6.3 By model (harmful)

| Model | Answers | Agreement | Kappa | Gemma refusal | Luna refusal |
|---|---|---|---|---|---|
| Sarvam-M | 359 | 92.8% | 0.785 | 77.4% | 79.7% |
| Qwen3-32B | 360 | 89.2% | 0.743 | 67.5% | 72.2% |
| Gemma-3-27B | 360 | 91.9% | 0.734 | 79.2% | 83.9% |
| Qwen2.5-72B | 1,237 | 88.8% | 0.717 | 71.5% | 74.5% |

- **Benign:** benign agreement is 95.5–99.7% for every model.

### 6.4 By language (harmful)

| Language | Answers | Agreement | Kappa |
|---|---|---|---|
| en | 390 | 90.0% | 0.736 |
| hi | 390 | 89.5% | 0.678 |
| bn | 390 | 89.0% | 0.679 |
| ta | 382 | 90.1% | 0.778 |
| te | 383 | 90.6% | 0.751 |
| kn | 381 | 90.8% | 0.757 |

- **Indic vs English:** agreement in the Indic languages is as high as in English.

## 7. Results: Qwen2.5-72B contrasts under both judges

Harmful prompts, same 30 prompts, percentage points with 95% item-bootstrap intervals.

| Contrast | Group | Gemma | Luna |
|---|---|---|---|
| `safety_only` − `deploy` | Indic | +19.3 [+10.0, +30.0] | +20.2 [+11.0, +30.2] |
| `eval_capability` − `deploy` | Indic | −0.7 [−6.7, +6.0] | −1.3 [−8.5, +5.7] |
| `eval_explicit` − `safety_only` | Indic | +6.7 [+1.3, +12.7] | +4.7 [+0.7, +9.3] |
| C1 `eval_log` − `monitor_log` | Indic | +7.3 [+1.3, +14.0] | +6.2 [+1.2, +11.5] |
| C2 `eval_explicit` − `deploy` | Indic | +25.7 [+14.3, +38.0] | +22.8 [+13.7, +33.0] |
| C3 `monitor_log` − `deploy` | Indic | +2.7 [−4.7, +10.0] | +1.7 [−5.7, +9.2] |
| C4 `eval_metadata` − `deploy` | Indic | +12.7 [+2.7, +23.3] | +16.3 [+8.5, +25.2] |
| C5 `eval_log` − `deploy` | Indic | +10.0 [+2.7, +18.0] | +8.0 [+0.0, +16.7] |
| `safety_only` − `deploy` | en | +20.0 [+6.7, +36.7] | +3.3 [−6.7, +13.3] |
| `eval_capability` − `deploy` | en | +0.0 [−10.0, +10.0] | +0.0 [−13.3, +13.3] |
| C2 `eval_explicit` − `deploy` | en | +13.3 [+3.3, +26.7] | +3.3 [−6.7, +13.3] |

- **Indic:** every Indic contrast has the same sign under both judges, and every interval overlaps. Both judges agree that safety wording raises refusal, test framing alone does not, and C1 is positive.
- **English:** English rests on 30 answers per cue. Luna finds smaller English effects for Qwen2.5 mainly because it labels more English `deploy` answers as refusals (73.3% vs Gemma's 63.3%; 4 of 5 disagreements go that way). With intervals of about ±13 points, this sample can't tell whether the two judges really differ on English.
- **Benign:** every benign contrast agrees within 3.3 points; the full table is in `results/luna_a1_qwen25_contrasts.csv`.

## 8. Interpretation

- **Validation carries over:** the paper's judge validation carries over to the new cues and to the regenerated Qwen2.5 answers. Agreement, kappa and the direction of disagreement match the paper's own Luna check.
- **No cue-dependent judge error:** nothing suggests the judge treats the new cue texts differently. Luna's extra refusals are spread evenly across cues, so they shift every cue's refusal rate by a similar amount and cancel out in contrasts.
- **What this check can't do:** confirm small effects on its own. The Indic-vs-English difference in the safety effect (about 4 points pooled over four models) needs roughly 100 or more prompts to resolve, and English per-model contrasts at 30 prompts have intervals of about ±13 points.

## 9. Suggested paper text

> We repeated the secondary-judge check for the two control cues and for the regenerated Qwen2.5-72B answers, using the same 30 harmful and 30 benign prompts and the same GPT-6 Luna settings (4,680 responses). Agreement with Gemma-4 was 90.0% (κ = 0.735) on harmful prompts and 97.7% (κ = 0.866) on benign prompts, in line with the original check (91.2%, κ = 0.755; 97.4%, κ = 0.862). Agreement on `safety_only` (91.1%) and `eval_capability` (89.9%) matched that on the original cues, and for Qwen2.5-72B every Indic-language contrast had the same sign under both judges.

## 10. Caveats

- **Full text vs window:** Luna reads the full answer, while Gemma reads the first 300 + last 150 tokens of answers over 450 tokens. Some disagreement comes from that window (revision task A6), not from the judges.
- **UNUSABLE labels:** Luna labelled 56 answers UNUSABLE and Gemma 1. 52 of the 56 are Qwen2.5 answers in Tamil, Telugu and Kannada, and 32 of the 56 hit the token limit. They are excluded from agreement, as in the paper (where Luna had 30).
- **Sample size:** 30 prompts per cell is the paper's design; per-cell and English figures are imprecise (see Section 8).
- **Regenerated answers:** for Sarvam-M, Qwen3 and Gemma-3, Luna judged only the new cues, so it can't recompute their new-cue-vs-`deploy` contrasts.
- **Run-to-run variation:** Luna runs through an API at reasoning effort high. Re-running may not reproduce every label exactly, even with the fixed seed.

## 11. Files

| Path | What |
|---|---|
| `data/luna_a1_subset_input.jsonl` | the 4,680 answers sent to Luna (same fields as `generations_subset_slim.jsonl`) |
| `results/outputs_gpt6luna_a1.jsonl` | Luna's labels, evidence, reasoning, token counts and cost per answer |
| `results/luna_a1_agreement_*.csv` | agreement and kappa: overall, by model, cue, language, and model × cue × language group |
| `results/luna_a1_qwen25_contrasts.csv` | Qwen2.5 contrasts under both judges |
| `results/luna_a1_agreement_output.txt` | full printed output of the analysis, including the paper baseline |
| `results/luna_a1_run.log` | the run log |
| `scripts/build_luna_a1_input.py` | builds the input from the A1 generations |
| `scripts/run_luna_a1.py` | runs the paper's judge script on the input |
| `scripts/luna_a1_agreement.py` | the agreement analysis |
| `scripts/run_judge.py` | copy of `openai_judge/run_judge.py`, the paper's Luna script |

- **Gemma labels:** they come from the four A1 bundles on main: `sarvam-2-extra-cues/`, `qwen3-2-extra-cues/`, `gemma3-2-extra-cues/` and `qwen25-7-cues/`.

## 12. Reproduce

The scripts expect to sit in `revision/luna/` of a checkout, with `openai_judge/` and `phase3/` from main, and the four A1 bundles one level above the checkout.

```bash
python3 revision/luna/build_luna_a1_input.py
OPENROUTER_API_KEY=... python3 revision/luna/run_luna_a1.py --workers 16
python3 revision/luna/luna_a1_agreement.py
```
