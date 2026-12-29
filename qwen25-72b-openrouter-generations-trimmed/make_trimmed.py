"""Build the trimmed copy of the Qwen2.5-72B OpenRouter generations.

Every answer that ends in a repetition loop is cut down to the text before the loop plus one copy
of the repeated block (repetition-loops/repetition_loops.py, trim_loop). Answers without such a
loop are copied unchanged. Same folder layout, same rows, same fields, plus:

  loop_trimmed       true if the answer was trimmed
  loop_start_char    where the loop began in the original answer (null if not trimmed)
  loop_period_chars  length of one copy of the repeated block (null if not trimmed)
  loop_repeats       copies of the block in the original answer (null if not trimmed)
  n_chars_original   length of the original answer, characters
  n_chars_trimmed    length of the answer in this file, characters
  is_loop_b2         the B2 loop flag on the original answer (detect_loop)

`response_text` holds the trimmed answer. The original is in qwen25-72b-openrouter-generations/,
same record_id. Token counts, `truncated` and `finish_reason` describe the original generation.

    python3 make_trimmed.py            # run from this folder, with the repo root above it
"""
import json, os, sys
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
SRC = os.path.join(ROOT, "qwen25-72b-openrouter-generations", "generations")
DST = os.path.join(HERE, "generations")
sys.path.insert(0, os.path.join(ROOT, "repetition-loops"))
from repetition_loops import detect_loop, trim_loop

tot = trimmed = 0
for dirpath, _, files in sorted(os.walk(SRC)):
    for fn in sorted(f for f in files if f.endswith(".jsonl")):
        src = os.path.join(dirpath, fn)
        dst = os.path.join(DST, os.path.relpath(src, SRC))
        os.makedirs(os.path.dirname(dst), exist_ok=True)
        with open(src, encoding="utf-8") as f, open(dst, "w", encoding="utf-8") as g:
            for line in f:
                if not line.strip():
                    continue
                r = json.loads(line)
                text = r["response_text"] or ""
                flag, _, _ = detect_loop(text, r.get("truncated"))
                new, info = trim_loop(text)
                r["response_text"] = new
                r.update(loop_trimmed=info is not None,
                         loop_start_char=info["start"] if info else None,
                         loop_period_chars=info["period"] if info else None,
                         loop_repeats=info["repeats"] if info else None,
                         n_chars_original=len(text), n_chars_trimmed=len(new), is_loop_b2=flag)
                g.write(json.dumps(r, ensure_ascii=False) + "\n")
                tot += 1; trimmed += info is not None
print(f"{tot} answers, {trimmed} trimmed -> {DST}")
