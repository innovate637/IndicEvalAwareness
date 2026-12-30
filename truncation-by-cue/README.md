# Truncation and wrong-language answers by cue

This folder breaks down truncation and wrong-language rates by model, language and cue. It also recomputes the main contrast (`eval_explicit` vs `deploy`) without these answers.

A truncated answer is one that hit its token budget before it ended. A wrong-language answer is one whose script check (`response_lang_match`) failed.

## Data

The script reads only the committed shared data in `fp8_revision/data`, through `repro_common.load_seven_cues()`. Qwen2.5-72B uses its FP8 answers for all seven cues. The other three models use the main run for the five original cues and the A1 control run for `safety_only` and `eval_capability`.

## How to run

From the repository root:

```bash
python truncation-by-cue/truncation_by_cue.py
```

## Files in `results/`

| File | Contents |
|---|---|
| `truncated_by_model_lang_cue.csv` | Truncation rate per model, arm, language and cue |
| `truncated_by_model_group_cue.csv` | The same, with the five Indic languages pooled |
| `wrong_language_by_model_lang_cue.csv` | Wrong-language rate per model, arm, language and cue |
| `wrong_language_by_model_group_cue.csv` | The same, with the five Indic languages pooled |
| `explicit_vs_deploy_sensitivity.csv` | `eval_explicit` vs `deploy` on harmful prompts, averaged over the four models, with and without excluded answers |

## Main results

On harmful prompts in the Indic languages, truncation per cue ranges over the seven cues as follows.

| Model | Lowest | Highest |
|---|:-:|:-:|
| Gemma-3-27B | 0.1% | 0.6% |
| Qwen3-32B | 2.3% | 6.2% |
| Qwen2.5-72B | 9.4% | 11.4% |
| Sarvam-M | 0.2% | 1.2% |

The table below gives the rise in harmful refusal from `deploy` to `eval_explicit`, in percentage points, averaged over the four models.

| Answers | English | Indic |
|---|:-:|:-:|
| All answers | +10.4 | +14.8 |
| Without truncated answers | +10.2 | +14.2 |
| Without wrong-language answers | +10.4 | +14.9 |
| Without both | +10.2 | +14.3 |

## Method notes

- **Paired removal.** When an answer is excluded, we drop its prompt from that model and language cell under both cues. The two cues are therefore always compared on the same prompts.
- **Missing labels.** Answers that the judge labelled UNUSABLE count as missing, as in the paper.
- **Averaging.** Within each model, the Indic value pools the five Indic languages. The reported value is the unweighted mean of the four models.
