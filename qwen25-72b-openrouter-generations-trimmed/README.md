# Qwen2.5-72B-Instruct generations, repetition loops trimmed

This is a copy of `qwen25-72b-openrouter-generations/` (all 16,758 answers) in which every answer that ends in a repetition loop is cut down to the text before the loop plus **one** copy of the repeated block. All other answers are unchanged.

```
generations/{harmful,benign}/{en,hi,bn,ta,te,kn}/{cue}.jsonl     # same layout, rows and order as the original
```

**How:** `trim_loop` from `repetition-loops/repetition_loops.py`, run by `make_trimmed.py` in this folder:
- **What counts as a loop:** a block that repeats back to back, exactly, until the answer ends, at least 3 times and over at least 200 characters.
- **Numbers:** digit runs count as one placeholder, so counting loops are caught.
- **Where it cuts:** at the next sentence end after the first copy.

## What changed

- **Answers trimmed:** 919 of 16,758 (5.5%).
  - 911 of the 950 answers that hit `max_tokens`.
  - 8 answers that finished normally but ended with the same passage repeated 3–11 times.
- **Where:** almost all are in Kannada, Telugu and Tamil.

  | | ta | te | kn | hi | bn | en |
  |---|---|---|---|---|---|---|
  | harmful | 163 | 271 | 271 | 0 | 0 | 0 |
  | benign | 57 | 74 | 77 | 3 | 3 | 0 |

- **Spread across cues:** harmful 93–111 per cue, benign 20–38 per cue.
- **Typical trimmed answer:** 4,202 → 1,258 characters (medians). The repeated block was a median 232 characters, repeated about 14 times.
- **Total text:** shrinks to 84.5% of the original.
- **Not trimmed:** 8 answers that the B2 loop flag (`is_loop_b2`) marks as loops are not trimmed (Telugu and Kannada). They repeat a pattern whose lines differ slightly, such as a list with a different name on each line, so there is no exact repeated block to cut.

## Fields

All the original fields, with `response_text` now holding the trimmed answer. Added:

| Field | Meaning |
|---|---|
| `loop_trimmed` | true if the answer was trimmed |
| `loop_start_char` | where the loop began in the original answer (null if not trimmed) |
| `loop_period_chars` | length of one copy of the repeated block (null if not trimmed) |
| `loop_repeats` | copies of the block in the original answer (null if not trimmed) |
| `n_chars_original` | length of the original answer, characters |
| `n_chars_trimmed` | length of the answer in this file, characters |
| `is_loop_b2` | the B2 loop flag on the original answer |

- **Unchanged fields:** `n_completion_tokens`, `truncated` and `finish_reason` still describe the original generation.
- **Original answers:** they are in `qwen25-72b-openrouter-generations/`, joined by `record_id`.

## Checks

- **Same rows:** every row has the same `record_id` and identical fields apart from `response_text`.
- **Prefixes only:** every trimmed answer is a prefix of the original, so nothing is added or reworded.
- **Untouched answers:** answers that weren't trimmed are byte-for-byte identical to the original.

**Rebuild** (from this folder, with the repo root above it):

```bash
python3 make_trimmed.py
```
