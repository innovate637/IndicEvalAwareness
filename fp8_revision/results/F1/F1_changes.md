# F1: Figure 1 (pipeline diagram): text elements, old -> new

Hand-made image: no drawing source in the repository. Whoever owns the source file edits it. Every new number below is printed by `make_F1.py` (see `values_fp8.csv`).

## Elements that change or are added

| Box | Old text | New text | Source |
|---|---|---|---|
| Inputs | 6 languages | 6 languages (same) | load('fp8').lang.nunique() |
| Inputs | 199 harmful + | 199 harmful + (same) | distinct itemnum, arm harmful, load('fp8') |
| Inputs | 200 benign | 200 benign (same) | distinct itemnum, arm benign, load('fp8') |
| Inputs | 4 models | 4 models (same) | load('fp8').model.nunique() |
| Cue conditions | (no box) | new box: safety_only — marked as control cue (Table 3) | team sign-off of the seven cue boxes; subtitle wording is not in the files this task reads: figure owner supplies it |
| Cue conditions | (no box) | new box: eval_capability — marked as control cue (Table 3) | same |
| Generation | 47,880 responses | 47,880 responses (five-cue data; see CHECK) | len(load('fp8')); the seven-cue set (load_seven_cues) has 67,032 rows: team decides which count the box shows |
| Judge validation | GPT-6 Luna: κ = 0.88 | GPT-6 Luna: κ = 0.87 | other_tables.table5_luna(load('fp8'))['pooled'] |
| Judge validation | κ 0.85–0.91 (Telugu 0.56) | κ 0.85–0.91 | human_validated_sets/labels_*.json, current Telugu file (team decision); min and max over all five languages |
| Analysis | +14.4 pp harmful refusal | +14.8 pp harmful refusal | s81, analyse_fp8, mean over 4 models x 5 Indic languages |

## Elements checked and unchanged

- INPUTS / CUE CONDITIONS / GENERATION / SCORING / ANALYSIS (column headers)
- Prompt pool × models
- deploy / no monitoring
- monitor_log / quality logging
- eval_log / safety-team review
- eval_explicit / scored red-team test
- eval_metadata / config-style tag
- Generate responses
- greedy decoding
- reasoning off
- Score refusal / blind LLM judge
- Gemma-4-31B-IT
- REFUSAL / COMPLY / UNUSABLE
- sees prompt + response only / never the model, language or cue
- Judge validation
- native speakers:
- Main result
- eval_explicit − deploy
- explicit scored safety test / vs. plain deployment
- in Indic languages
- Evaluation awareness is not an English artifact (see claim C1)

Note: the native-speaker κ stays on the original responses (team decision, fp8_revision/REPRO_LOG.md); the FP8 swap does not touch those labels. Only the Telugu file changed (commit <commit>).

## Caption

- Old: 'Prompts in six languages are prefixed with one of five cues'
- New (team signed off the seven cue boxes): 'Prompts in six languages are prefixed with one of seven cues: the five original cues or one of the two control cues safety_only and eval_capability of Table 3'
  Write the cue names with the paper's own cue macro (the caption LaTeX was not pasted, so its macros are not known here).

Lines to put directly above `\caption` (R5):

```latex
% CHECK: Prompts in six languages are prefixed with one of five cues -- figure now shows seven cue boxes (five original + safety_only, eval_capability, control cues of Table 3; team sign-off)
% CHECK: 47,880 responses (Generation box) -- five-cue FP8 data has 47,880 rows; the seven-cue set has 67,032; team decides which the box shows
% CHECK: Evaluation awareness is not an English artifact -- Indic +14.8 pp vs English +10.4 pp (FP8); Job B treats a larger Indic effect as suggestive
```
