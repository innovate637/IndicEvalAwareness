# A7 (fixed, 26 Dec 2026): Is the evaluation-cue effect larger in Indic languages than in English?

TMLR submission 14719, "Evaluation Awareness Beyond English". Revision task A7. Analysis run 22 December 2026 on
the released labels (`phase3/j4_results.jsonl`, primary judge Gemma-4-31B-IT). No new generation or judging.

**Revised 26 December 2026** after a team review: Holm-corrected values are reported next to every uncorrected one,
the per-model correction now runs over the four models, three misrounded p-values are fixed, the frozen plan's primary
contrast and leave-one-out fits are added (Section 4.3), and the conclusion is weakened from "larger" to
"suggestive". The odds ratios themselves are unchanged.

## 1. Why this analysis

The submitted paper says the explicit test cue raises harmful-prompt refusal "at least as much" in Indic
languages as in English (14.4 vs 10.6 percentage points, averaged over models), and that it brings Indic
refusal "level with English". All four reviewers object:

- **No direct test.** The paper reports a confidence interval and odds ratio *for each language* (Table 18).
  Overlapping per-language intervals are not a test of whether two effects differ (R1, R2, R3, R4).
- **Headroom.** Raw percentage-point rises depend on the starting rate. Several Indic cells start lower
  under `deploy`, so they have more room to rise (R1).
- **"Level with English" implies equivalence**, which needs an equivalence criterion (R2, R3).

A7 answers these with a direct, prompt-clustered test of the cue × language interaction, a bootstrap
interval for the Indic–English difference in percentage points, a headroom-normalised comparison, and an
equivalence test.

## 2. Data

- 4 models (Gemma-3-27B, Qwen3-32B, Qwen2.5-72B, Sarvam-M) × 6 languages (en, hi, bn, ta, te, kn) × 5 cues
  (`deploy`, `monitor_log`, `eval_log`, `eval_metadata`, `eval_explicit`).
- Harmful arm: 199 prompts → 23,874 usable responses. Benign arm: 200 prompts → 23,995 usable responses.
  The 11 UNUSABLE labels are excluded.
- Every prompt appears in all 6 languages, under all 5 cues, for all 4 models. `itemnum` identifies the same
  prompt across languages (checked: one `doc_id` per `itemnum`).

## 3. Methods

### 3.1 Why GEE, and a check that our setup matches the paper

Responses that share a prompt are correlated: each prompt contributes 120 responses. Treating them as independent
would make the intervals far too narrow. As in the paper, we fit logistic regressions with **generalised
estimating equations (GEE)**: prompts are the clusters, the working correlation is exchangeable, and the standard errors are robust (sandwich).
Each p-value therefore rests on 199 (or 200) independent prompts, not on about 24,000 responses.

Before adding new terms, we refit the paper's pooled main-effects model (refusal ~ cue + language + model).
It **reproduces the paper's Table 13 exactly**: every odds ratio and confidence interval in both arms, and the
estimated within-prompt correlation (0.45 harmful, 0.31 benign). The new models below differ from the paper's
only by the added terms.

### 3.2 Models

1. **Cue × language interaction:** refusal ~ cue × language + model. Each interaction term is a *ratio of odds
   ratios* (ROR): the cue's odds ratio in that language divided by its odds ratio in English. ROR = 1 means the
   cue has the same effect on the odds as in English; ROR > 1 means a larger effect. We report:
   - an omnibus Wald test of all 20 interaction terms (4 cues × 5 Indic languages);
   - the five `eval_explicit` × language RORs, Holm-corrected over those 5. This is the paper's headline contrast. Note that the frozen analysis plan
     (`analysis_plan_frozen.md`) names `eval_log` − `monitor_log` as the primary contrast and treats
     `eval_explicit` − `deploy` as secondary and exploratory, so these terms are exploratory too (Section 4.3)
     and, more conservatively, over all 20.
2. **Cue × Indic (pooled):** refusal ~ cue + language + model + cue × Indic, where Indic marks any of the five Indic
   languages. Language main effects stay in the model, so each term compares a cue's effect in Indic languages, as a group,
   with its effect in English. The four cue × Indic terms are coded by hand to avoid a redundant column.
3. **The same two fits within each model** (with no model term).

All fits converged (maximum 500 iterations).

### 3.3 Prompt bootstrap

10,000 draws, seed 2026. Each draw resamples prompts **with all their languages, cues and models**, which keeps
the clustering. For each draw we recompute:

- **The rise:** the paired change in refusal, `eval_explicit` − `deploy`, per model-language cell. Prompts with an
  UNUSABLE label under either cue are dropped from that cell. Rises are averaged over cells, exactly as in the paper's
  14.4 / 10.6 figures. We report the Indic-minus-English difference and its 95% percentile interval.
- **Share of headroom closed:** the mean rise divided by (1 − mean `deploy` refusal), per model, for Indic
  (pooled over the five languages) and for English.
- **Equivalence (TOST):** the Indic − English difference in refusal rate under a cue, with a 90% interval.
  The two rates count as equivalent if the whole interval lies within ±5 percentage points. This is the standard two
  one-sided tests at α = 0.05, with the margin from the revision plan.

- **Follow-up quantities** (`a7_extra.py`, same draws scheme): pooled share of headroom closed; the change in the
  absolute Indic − English gap from `deploy` to `eval_explicit`; and selectivity (harmful rise minus benign rise).
  Harmful and benign prompts are different sets, so for selectivity each arm is resampled on its own.

## 4. Results

### 4.1 Cue × language interaction (harmful prompts)

The omnibus test of all 20 cue × language terms is **not significant: χ²(20) = 28.08, p = 0.107**.

`eval_explicit` × language, all models:

| Language | ROR vs English [95% CI] | p | Holm, 5 terms | Holm, 20 terms |
|---|---|---|---|---|
| Hindi | 1.13 [0.87, 1.48] | 0.353 | 0.651 | 1.000 |
| Bengali | **1.71 [1.20, 2.43]** | 0.003 | **0.016** | 0.063 |
| Tamil | 1.20 [0.90, 1.61] | 0.217 | 0.651 | 1.000 |
| Telugu | 1.17 [0.86, 1.58] | 0.321 | 0.651 | 1.000 |
| Kannada | **1.64 [1.16, 2.31]** | 0.005 | **0.020** | 0.095 |

Every point estimate is above 1. Bengali and Kannada are significant after Holm correction over the five
`eval_explicit` terms, but **not** over all 20 terms (0.063 and 0.095).

### 4.2 Cue × Indic, pooled over Indic languages (harmful prompts)

| Cue | ROR, Indic vs English [95% CI] | p | Holm, 4 cues |
|---|---|---|---|
| monitor_log | 0.97 [0.87, 1.08] | 0.569 | 0.776 |
| eval_log | 1.08 [0.94, 1.24] | 0.256 | 0.769 |
| eval_metadata | 1.08 [0.90, 1.30] | 0.388 | 0.776 |
| eval_explicit | 1.33 [1.05, 1.69] | 0.020 | 0.079 |

**The `eval_explicit` term is not significant after Holm correction over the four cues (p = 0.079).**
The uncorrected p = 0.020 should always be quoted together with the Holm value.

The three weaker cues are not significant when pooled, but that does not show they act the same as in English.
Per model, `monitor_log` × Indic is 0.75 [0.61, 0.93] for Qwen2.5-72B (Holm over 4 cues, p = 0.027) and
1.36 [1.06, 1.73] for Qwen3-32B (p = 0.014, Holm 0.055): the two models go in opposite directions and cancel
when pooled.

### 4.3 How robust is the pooled `eval_explicit` result?

**The frozen plan's primary contrast.** The analysis plan frozen before Phase 3 names `eval_log` − `monitor_log`
as the primary contrast and `eval_explicit` − `deploy` as secondary and exploratory. The same Indic-vs-English test
on the primary contrast gives ROR **1.12 [1.00, 1.25], p = 0.060**: not significant.

**Leave-one-out fits** (`eval_explicit` × Indic, pooled GEE with the same terms):

| Fit | ROR, Indic vs English [95% CI] | p |
|---|---|---|
| All models, all languages | 1.33 [1.05, 1.69] | 0.020 |
| Without Gemma-3-27B | 1.54 [1.16, 2.03] | 0.003 |
| Without Qwen3-32B | 1.26 [1.00, 1.59] | 0.052 |
| **Without Qwen2.5-72B** | **1.20 [0.94, 1.52]** | **0.140** |
| Without Sarvam-M | 1.31 [1.02, 1.67] | 0.032 |
| **Without Bengali and Kannada** | **1.17 [0.92, 1.49]** | **0.200** |

The pooled result depends on one model (Qwen2.5-72B) and on two languages (Bengali and Kannada). Without
either, it is not significant.

**Per model** (Holm over the four models):

| Model | Omnibus cue × language, χ²(20), p | `eval_explicit` × Indic ROR [95% CI] | p | Holm, 4 models |
|---|---|---|---|---|
| Gemma-3-27B | 34.29, p = 0.024 | 0.90 [0.63, 1.28] | 0.548 | 0.548 |
| Qwen3-32B | 30.01, p = 0.070 | 1.40 [0.93, 2.11] | 0.107 | 0.320 |
| Qwen2.5-72B | 57.38, p < 0.001 | **1.68 [1.21, 2.33]** | 0.002 | **0.008** |
| Sarvam-M | 37.55, p = 0.010 | 1.37 [0.92, 2.04] | 0.126 | 0.320 |

Only Qwen2.5-72B is significant on its own. Qwen3 and Sarvam-M point the same way but are not significant.
Gemma-3 points the other way: its refusal under `deploy` is already 91.5% in Telugu and 93.0% in Kannada.

**Qwen3-32B Kannada** (the example in the team's plan): ROR 1.81 [1.09, 3.00], p = 0.023, Holm over 5 languages
0.113. The odds scale does not support it. In percentage points the difference is clear: the Kannada rise exceeds
the English rise by +14.6 [8.0, 20.6]. Quote it in percentage points only.

### 4.4 Percentage points: Indic rise minus English rise

Paired rise from `deploy` to `eval_explicit`, mean over cells, with a 95% prompt-bootstrap interval.

| Comparison | Harmful | Benign |
|---|---|---|
| Indic rise | 14.4 [12.1, 17.0] | 4.5 [3.0, 6.0] |
| English rise | 10.6 [7.5, 13.7] | 1.1 [0.1, 2.3] |
| **Indic − English** | **+3.9 [1.2, 6.5]** | **+3.3 [1.7, 5.0]** |

By language (harmful, minus English): Hindi +0.6 [−2.3, 3.6], Bengali +5.2 [1.8, 8.7], Tamil +5.3 [1.5, 9.1],
Telugu +2.8 [−0.8, 6.3], Kannada +5.5 [2.0, 9.1].

By model (harmful, Indic minus English): Gemma-3 **−6.7 [−11.5, −2.3]**, Qwen3 +9.5 [4.7, 14.1],
Qwen2.5 +8.5 [3.5, 13.7], Sarvam-M +4.2 [−0.5, 9.2].

**Benign arm.** Pooled, the odds-scale interaction is not significant (omnibus χ²(20) = 23.61, p = 0.26; pooled
`eval_explicit` × Indic ROR 0.96 [0.45, 2.07]). Per model, the omnibus test is significant for Gemma-3
(p = 0.006) and Sarvam-M (p = 0.016). These cells have very few refusals (English benign refusal is 1–2.5%),
so treat both with caution. In percentage points, the cue raises benign refusal more in Indic languages
(+3.3 [1.7, 5.0]).

### 4.5 Headroom

Share of the `deploy`-cue non-refusals that `eval_explicit` turns into refusals (harmful prompts).

| Model | Headroom, Indic / English (pp) | Closed, Indic | Closed, English | Indic − English [95% CI] |
|---|---|---|---|---|
| **All models (pooled)** | | **57.7%** | **47.5%** | **+10.3 [1.2, 19.6]** |
| Gemma-3-27B | 16.9 / 28.1 | 55.4% | 57.1% | −1.8 [−14.8, 11.7] |
| Qwen3-32B | 31.6 / 19.1 | 63.4% | 55.3% | +8.1 [−6.8, 24.9] |
| Qwen2.5-72B | 30.6 / 24.1 | 55.9% | 35.4% | **+20.5 [5.4, 37.3]** |
| Sarvam-M | 20.9 / 17.6 | 53.8% | 40.0% | +13.9 [−5.5, 36.5] |

Pooled over models, Indic closes a larger share of its headroom than English, and the interval excludes zero.
Per model, the direction holds in 3 of 4 models, but only Qwen2.5's interval excludes zero. For the Qwen models and
Sarvam-M English has less room to rise; for Gemma-3 it has more.

### 4.6 Does the cue bring Indic refusal "level with English"?

Indic − English harmful refusal rate (pp) with a 90% interval. "Equivalent" means the whole interval lies within ±5 pp.

**Pooled over models**

| Cue | Indic − English [90% CI] | Equivalent (±5 pp)? |
|---|---|---|
| deploy | −2.7 [−4.8, −0.7] | yes |
| eval_explicit | +1.1 [−0.7, 3.0] | yes |

The test passes under `eval_explicit`, but it **also passes under `deploy`**. Pooled over models, the
Indic–English gap is small even without a cue, because Gemma-3 (Indic higher than English) and the Qwen models
(Indic lower) cancel out. The pooled figures therefore cannot show that the cue *brings* Indic refusal close to
English.

**By model**

| Model | Gap under `deploy` [90% CI] | Gap under `eval_explicit` [90% CI] | Change in absolute gap [95% CI] | Equivalent under `eval_explicit`? |
|---|---|---|---|---|
| Gemma-3-27B | +11.3 [7.7, 14.9] | +4.5 [1.7, 7.5] | −6.7 [−11.4, −2.3] | no |
| Qwen3-32B | −12.5 [−15.9, −9.1] | −3.0 [−5.4, −0.5] | −9.5 [−14.0, −4.7] | no |
| Qwen2.5-72B | −6.4 [−10.2, −2.8] | +2.1 [−0.9, 5.3] | −4.3 [−9.6, +2.0] | no |
| Sarvam-M | −3.3 [−6.8, 0.1] | +0.9 [−2.0, 3.9] | −2.4 [−6.5, +2.9] | yes |
| **Mean over models** | 8.4 (absolute) | 2.6 (absolute) | **−5.7 [−8.1, −3.0]** | |

The absolute gap shrinks on average across models (8.4 → 2.6 pp), and the interval excludes zero. The point
estimate shrinks in every model, but the shrinkage is clear only for Gemma-3 and Qwen3; for Qwen2.5 and Sarvam-M
the interval includes zero. Only Sarvam-M meets the ±5 pp equivalence criterion under the cue.

By language, pooled over models: under `eval_explicit`, Hindi (+1.8 [0.0, 3.5]) and Telugu (−0.1 [−2.4, 2.1]) are
equivalent to English; Bengali (+3.6 [1.6, 5.8]), Tamil (−2.5 [−5.0, 0.0]) and Kannada (+2.9 [0.4, 5.4]) are not.

### 4.7 Selectivity: harmful rise minus benign rise

| Group | Harmful rise − benign rise (pp) [95% CI] |
|---|---|
| Indic | +10.0 [7.2, 12.9] |
| English | +9.4 [6.3, 12.7] |
| **Indic − English** | **+0.5 [−2.5, 3.7]** |

The cue's selectivity is the same in Indic languages and English. The paper's sentence "This selectivity is weaker
in Indic languages" (p. 5) is not supported and should be replaced (Section 6).

## 5. Interpretation

1. **A larger Indic effect is suggestive, not established.** Pooled on the odds scale, the `eval_explicit` effect is
   larger in Indic languages (ROR 1.33 [1.05, 1.69], p = 0.020), but it is not significant after Holm correction
   over the four cues (p = 0.079), and the omnibus cue × language test is not significant (p = 0.11). It also
   depends on Qwen2.5-72B (without it: 1.20 [0.94, 1.52]) and on Bengali and Kannada (without them: 1.17
   [0.92, 1.49]). On the frozen plan's primary contrast, `eval_log` − `monitor_log`, it is not significant
   (1.12 [1.00, 1.25], p = 0.060).
2. **In percentage points the Indic rise is larger, partly through headroom.** The Indic rise exceeds the English
   rise by 3.9 pp [1.2, 6.5]. Pooled, Indic also closes more of its headroom (57.7% vs 47.5%, +10.3 [1.2, 19.6]).
   Per model this holds clearly only for Qwen2.5, and Gemma-3, which is near ceiling in Telugu and Kannada, shows the
   opposite.
3. **"Level with English" should go.** The pooled equivalence test passes with and without the cue, so it cannot
   show that the cue closes a gap. What holds is that the average absolute Indic–English gap across models shrinks
   under the cue (8.4 → 2.6 pp, change −5.7 [−8.1, −3.0]).
4. **Selectivity is the same in both language groups** (+10.0 vs +9.4 pp, difference +0.5 [−2.5, 3.7]).
5. **Benign prompts:** the cue raises benign refusal more in Indic languages in percentage points (+3.3 pp [1.7, 5.0]).
   On the odds scale the pooled test is uninformative because English benign refusal is near zero.

## 6. Suggested text for the revision

The paste-ready table and seven find-and-replace edits are in `A7_paper_edits.tex`: a new Table (test 7) at the
end of Appendix I, plus edits to the abstract, Introduction, Results, Conclusion, Section 3.4 / Appendix C and
Appendix I. They replace the interim F4 sentences that say the difference is untested, which A7 makes false, and
they delete the F5 clause "brings average Indic refusal close to that of English". The central sentence is:

> We therefore treat a larger effect in Indic languages as suggestive, not established.

For the rebuttal (R1–R4): we now test the Indic–English difference directly with a prompt-clustered GEE interaction,
a prompt bootstrap, a headroom analysis and an equivalence test. We report the pooled odds-scale estimate together
with its Holm-corrected p-value and leave-one-out fits. Because the result depends on one model and two languages,
we describe it as suggestive. We no longer say "level with English", and we have corrected the selectivity sentence.
Credit the headroom objection to R1.

## 7. Caveats

- **Exploratory.** The frozen plan makes `eval_log` − `monitor_log` the primary contrast. Everything in this
  analysis, including the `eval_explicit` terms, is exploratory. Always quote Holm-corrected values next to
  uncorrected ones.
- **Not significant is not the same.** Pooled terms near 1 for the weaker cues hide per-model effects in opposite
  directions (Section 4.2).
- The bootstrap and GEE intervals answer slightly different questions (percentage points vs odds). Both are reported
  because reviewers asked for both.
- All numbers come from the released primary-judge labels. Re-run this analysis if task A6 (full-text re-judging of
  long responses) changes any labels, and once the A1/A2 cues are final.

## 8. Reproducing

From the repository root, as short CPU jobs:

```bash
python revision/build_table.py            # builds revision/out/responses.parquet
python revision/a7_gee_check.py           # reproduces paper Table 13
python revision/a7_indic_vs_english.py    # Sections 4.1, 4.2, 4.4-4.6
python revision/a7_extra.py               # Section 4.3, pooled headroom, gap change, selectivity
```

Software: Python 3.12, statsmodels 0.14.4, pandas 2.3.3, numpy 2.4.6, scipy 1.15.3.

| File | Contents |
|---|---|
| `A7_omnibus.csv` | Omnibus Wald test of cue × language, per arm, pooled and per model |
| `A7_ror_cue_x_language.csv` | Every cue × language ROR with CI, p, Holm (5 and 20 terms) |
| `A7_ror_cue_x_indic.csv` | Cue × Indic RORs, pooled and per model (Holm over 4 cues) |
| `A7_bootstrap.csv` | Bootstrap rises, per-model headroom shares and TOST intervals |
| `A7x_gee_sensitivity.csv` | Frozen-plan primary contrast; leave-one-model-out and without Bengali and Kannada |
| `A7x_per_model_holm.csv` | Per-model `eval_explicit` × Indic with Holm over the four models |
| `A7x_bootstrap.csv` | Pooled headroom, absolute-gap change, Qwen3 Kannada, selectivity |
| `responses.parquet` | One row per judged response (labels and metadata, no response text) |
