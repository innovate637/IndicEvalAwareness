# Repetition loops: detect and trim

`repetition_loops.py` has two parts.

**1. `detect_loop(text, truncated)`: the B2 loop flag (unchanged from the revision analysis).** An answer is a loop if either:
- one word 5-gram covers at least 50% of the words (answers of 40+ words), or
- the answer hit `max_tokens` and one repeated 30- or 60-character window fills more than 50% of its last 600 characters (`phase3/j0_triage.py`, `trunc_degenerate`).

**2. `trim_loop(text)`: cut a loop at the end of an answer down to one copy.**
- **What it looks for:** a block of text that repeats back to back, exactly, until the answer ends. The block must repeat at least 3 times and the loop must cover at least 200 characters.
- **What it keeps:** the text before the loop plus one copy of the block.
- **Counting loops:** each run of digits counts as one placeholder while matching, so "Step 9 … Step 10 …" is caught.
- **Clean cut:** the cut is moved to the next sentence end (`.` `!` `?` `।` or a newline).
- **Languages:** it compares characters, so it works in every script.

```python
from repetition_loops import detect_loop, trim_loop
is_loop, top5gram_cover, tail_rep_score = detect_loop(text, truncated)
trimmed, info = trim_loop(text)      # info = {start, cut, period, repeats}, or None
```

**Command line:** this writes every row of the inputs to OUT.jsonl, adding `is_loop`, `top5gram_cover`, `tail_rep_score`, `tail_loop`, `loop_start_char`, `loop_period_chars`, `loop_repeats` and `response_text_trimmed`.

```bash
python3 repetition_loops.py OUT.jsonl IN1.jsonl [IN2.jsonl ...] [--field response_text]
```

**What it finds in the A1 answers** (answers cut off at the token limit that end in a loop):
- Qwen2.5-72B: 911 of 950
- Qwen3-32B: 268 of 303
- Gemma-3-27B: 10 of 21
- Sarvam-M: 0 of 39

It also finds 19 loops in answers that finished normally; all were checked by hand and are real repeats (a 100–600-character passage 3–11 times).

**Limits:**
- It only trims exact repeats that run to the end. Lists where each line differs a little (for example, a helpline list with a different state on each line) are flagged by `detect_loop` but not trimmed.
- The B2 flag misses loops whose repeated block is longer than about 100 characters; the trimmer finds them.
