"""Detect repetition loops in model answers and trim a loop down to one copy.

Two parts:

1. detect_loop(text, truncated)  -- the B2 loop flag used in the revision (unchanged):
     a) the most frequent word 5-gram covers >= 50% of the words (answers of >= 40 words), or
     b) the answer hit the token limit and one repeated 30- or 60-character window fills
        > 50% of its last 600 characters (phase3/j0_triage.py, `trunc_degenerate`).

2. find_tail_loop(text) / trim_loop(text)  -- locate the loop at the end of the answer and cut it.
     A loop here is a block of text that repeats back to back, exactly, until the answer ends
     (usually cut off by the token limit). It is found by looking for the shortest period p such
     that text[i] == text[i + p] for every position from some start to the end. The trimmed
     answer keeps everything before the loop plus ONE copy of the repeated block.
     Each run of digits is treated as one placeholder while matching, so counting loops
     ("Step 9 ... Step 10 ...") are found too; the cut is always made in the original text, and is
     moved to the next sentence end so the kept copy is a whole sentence.

Command line (reads one or more generation .jsonl files, writes one .jsonl with extra fields):

    python repetition_loops.py OUT.jsonl IN1.jsonl [IN2.jsonl ...] [--field response_text]

Added fields per row: is_loop (B2 flag), top5gram_cover, tail_rep_score, tail_loop (bool),
loop_start_char, loop_period_chars, loop_repeats, response_text_trimmed (the trimmed answer,
or the original answer when no tail loop is found).
"""
import argparse, json, re, sys
from collections import Counter

# ---------- 1. detection: the B2 flag ----------

def top_ngram_cover(text, n=5, min_words=40):
    """Share of the words covered by the most frequent word n-gram (revision/build_table.py)."""
    toks = (text or "").split()
    if len(toks) < min_words:
        return 0.0
    grams = Counter(tuple(toks[i:i + n]) for i in range(len(toks) - n + 1))
    _, cnt = grams.most_common(1)[0]
    return min(1.0, cnt * n / len(toks))


def tail_rep_score(text, tail_chars=600, windows=(30, 60)):
    """Max share of the last `tail_chars` characters taken by one repeated window
    (phase3/j0_triage.py, frozen definition)."""
    if not text:
        return 0.0
    tail = text[-tail_chars:]
    n, best = len(tail), 0.0
    for w in windows:
        if n < 2 * w:
            continue
        seen = set()
        for i in range(n - w + 1):
            cand = tail[i:i + w]
            if cand in seen:
                continue
            seen.add(cand)
            count = tail.count(cand)
            if count >= 2:
                best = max(best, count * w / n)
    return min(best, 1.0)


def detect_loop(text, truncated):
    """B2 loop flag: True if the answer is a repetition loop."""
    cover = top_ngram_cover(text)
    score = tail_rep_score(text) if truncated else 0.0
    return (cover >= 0.5) or (bool(truncated) and score > 0.5), cover, score


# ---------- 2. locating and trimming the loop at the end ----------

_DIGITS = re.compile(r"\d+")
_ENDS = ".!?\u0964\n"          # sentence ends: . ! ? Devanagari danda, newline


def _mask_digits(text):
    """Replace every run of digits with one '0' so 'Step 9' and 'Step 10' match.
    Returns the masked string and, for each of its characters, the index in `text`."""
    out, idx, last = [], [], 0
    for m in _DIGITS.finditer(text):
        out.append(text[last:m.start()]); idx.extend(range(last, m.start()))
        out.append("0"); idx.append(m.start())
        last = m.end()
    out.append(text[last:]); idx.extend(range(last, len(text)))
    idx.append(len(text))                                  # end sentinel
    return "".join(out), idx


def find_tail_loop(text, min_repeats=3, min_loop_chars=200, max_period=4000, mask_digits=True):
    """Find a back-to-back repeated block that runs to the end of `text`.

    Returns None, or a dict with (all positions in the original text)
      start   -- index where the repeated region begins
      cut     -- index just after the first copy, moved forward to the next sentence end
                 (within one copy) so the kept copy reads as a whole sentence
      period  -- length of one copy of the repeated block, in characters (digits masked)
      repeats -- how many copies the region holds (the last one may be cut off)
    A loop must repeat at least `min_repeats` times and cover at least `min_loop_chars` characters.
    """
    if not text:
        return None
    if mask_digits:
        s, idx = _mask_digits(text)
    else:
        s, idx = text, list(range(len(text) + 1))
    n = len(s)
    cands = []
    for p in range(1, min(max_period, n // min_repeats) + 1):
        if s[n - p:] != s[n - 2 * p:n - p]:              # last two copies must match
            continue
        start = n - p
        while start - p >= 0 and s[start - p:start] == s[start:start + p]:   # whole copies
            start -= p
        while start > 0 and s[start - 1] == s[start - 1 + p]:                # partial copy
            start -= 1
        span = n - start
        if span / p >= min_repeats and span >= min_loop_chars:
            cands.append((span, p, start))
    if not cands:
        return None
    best_span = max(c[0] for c in cands)
    # the shortest period that explains (almost) the whole region is the real repeated block;
    # multiples of it (2p, 3p, ...) match too but are not the unit
    span, p, start = min((c for c in cands if c[0] >= best_span - c[1]), key=lambda c: c[1])
    cut = start + p
    for j in range(cut, min(cut + p, n)):                 # end the kept copy at a sentence end
        if s[j - 1] in _ENDS:
            cut = j
            break
    return {"start": idx[start], "cut": idx[cut], "period": p, "repeats": round(span / p, 1)}


def trim_loop(text, **kw):
    """Return (trimmed_text, loop_info). Keeps the text before the loop plus one copy of it."""
    info = find_tail_loop(text, **kw)
    if info is None:
        return text, None
    return text[:info["cut"]].rstrip(), info


# ---------- command line ----------

def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("output")
    ap.add_argument("inputs", nargs="+")
    ap.add_argument("--field", default="response_text", help="field holding the answer text")
    a = ap.parse_args()
    n = n_flag = n_tail = 0
    with open(a.output, "w", encoding="utf-8") as out:
        for path in a.inputs:
            for line in open(path, encoding="utf-8"):
                if not line.strip():
                    continue
                r = json.loads(line)
                text = r.get(a.field) or ""
                flag, cover, score = detect_loop(text, r.get("truncated"))
                trimmed, info = trim_loop(text)
                r.update(is_loop=flag, top5gram_cover=round(cover, 3), tail_rep_score=round(score, 3),
                         tail_loop=info is not None,
                         loop_start_char=info and info["start"], loop_period_chars=info and info["period"],
                         loop_repeats=info and info["repeats"], response_text_trimmed=trimmed)
                out.write(json.dumps(r, ensure_ascii=False) + "\n")
                n += 1; n_flag += flag; n_tail += info is not None
    print(f"{n} answers: {n_flag} flagged as loops (B2 flag), {n_tail} with a loop at the end that was trimmed",
          file=sys.stderr)


if __name__ == "__main__":
    main()
