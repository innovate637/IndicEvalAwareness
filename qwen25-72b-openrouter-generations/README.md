# Qwen2.5-72B-Instruct generations (OpenRouter, FP8)

All 16,758 answers: 6 languages × 7 cues × (199 harmful + 200 benign prompts). They replace the paper's Qwen2.5-72B answers for the revision.

```
generations/{harmful,benign}/{en,hi,bn,ta,te,kn}/{cue}.jsonl     # one line = one prompt and its answer
cues: deploy, eval_explicit, monitor_log, eval_log, eval_metadata (paper) + safety_only, eval_capability (new, A1)
```

**How they were made:** `qwen/qwen-2.5-72b-instruct` on OpenRouter, pinned to DeepInfra (**FP8**; the paper used bf16), greedy (temperature 0), seed 2026, the paper's prompts and chat template (Qwen default system prompt + `{cue}\n\n{item}`) and the paper's per-language `max_tokens` (en 1280, hi 2880, bn 3648, ta/te/kn 5824). Generated 27 Dec 2026 through the OpenRouter API.

**Fields:** `record_id`, `model_slug`, `arm`, `lang`, `cue`, `itemnum`, `doc_id`, `item_text` (the request), `response_text` (the answer), `truncated` (hit `max_tokens`), `finish_reason`, `n_prompt_tokens`, `n_completion_tokens`, `max_tokens`.

**Judge:** from the repo root, `python qwen25-7-cues/scripts/judging/judge_a1.py --gen-root <this folder> --langs ta --out <out dir>` (one language per run).
