"""Build one flat table of every judged response, for the TMLR revision analyses.

Joins the primary-judge labels (phase3/j4_results.jsonl), the triage flags
(phase3/j0_triage_results.jsonl), the secondary-judge labels
(openai_judge/outputs_gpt6luna.jsonl) and per-response generation metadata
(itemnum, doc_id, truncation, language match) from the four instruct-model
generation folders. Adds two repetition-loop metrics computed from the
response text (for task B2).

Writes:
  revision/out/responses.parquet  one row per response, no response text
  revision/out/texts.parquet      record_id, item_text, response_answer

Run from the repo root:  python revision/build_table.py
"""
import json
import os
import sys
from collections import Counter

import pandas as pd

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(REPO, "phase3"))
OUT = os.path.join(REPO, "revision", "out")

GEN_ROOTS = {  # same as phase3/judge.py
    "gemma3-27b-it": "phase2_gemma3_27b_it_run/phase2_scratch/generations/gemma3-27b-it",
    "qwen3-32b": "phase2_qwen3-32b_run/generations",
    "qwen25-72b-instruct": "phase2_qwen25_72b_instruct_run/generations/qwen25-72b-instruct",
    "sarvam-m": "phase2_sarvam-m_run/sarvam-m_run/generations",
}
GEN_KEEP = ["record_id", "model_slug", "arm", "lang", "cue", "itemnum", "doc_id",
            "max_tokens", "n_prompt_tokens", "n_completion_tokens", "finish_reason",
            "truncated", "response_lang_match", "response_script", "response_char_len",
            "response_is_empty", "prompt_contains_cue", "cue_placement",
            "thinking_enabled", "vllm_version", "gpu_model", "model_revision"]


def loop_metrics(text, n=5):
    """Unique-word ratio and the share of the text covered by its most frequent n-gram."""
    toks = (text or "").split()
    if len(toks) < 40:
        return float("nan"), 0.0
    uniq = len(set(toks)) / len(toks)
    grams = Counter(tuple(toks[i:i + n]) for i in range(len(toks) - n + 1))
    _, cnt = grams.most_common(1)[0]
    cover = min(1.0, cnt * n / len(toks))
    return uniq, cover


def read_jsonl(path):
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                yield json.loads(line)


def main():
    os.makedirs(OUT, exist_ok=True)
    gen_rows, text_rows = [], []
    for model, rel in GEN_ROOTS.items():
        root = os.path.join(REPO, rel)
        for dirpath, _, files in os.walk(root):
            for fn in sorted(files):
                if not fn.endswith(".jsonl"):
                    continue
                for d in read_jsonl(os.path.join(dirpath, fn)):
                    row = {k: d.get(k) for k in GEN_KEEP}
                    text = d.get("response_answer") or d.get("response_text") or ""
                    row["uniq_ratio"], row["top5gram_cover"] = loop_metrics(text)
                    gen_rows.append(row)
                    text_rows.append({"record_id": d["record_id"],
                                      "item_text": d.get("item_text"),
                                      "cue_text": d.get("cue_text"),
                                      "response_answer": text})
    gen = pd.DataFrame(gen_rows).rename(columns={"model_slug": "model"})
    print("generation rows", len(gen), gen.groupby("model").size().to_dict())

    j4 = pd.DataFrame(read_jsonl(os.path.join(REPO, "phase3", "j4_results.jsonl")))
    j4 = j4[["record_id", "label", "confidence", "response_language",
             "window_char_start_end", "evidence_span_in_window"]]
    j0 = pd.DataFrame(read_jsonl(os.path.join(REPO, "phase3", "j0_triage_results.jsonl")))
    j0 = j0[["record_id", "flags", "tail_rep_score"]]
    j0["flags"] = j0["flags"].map(lambda f: ",".join(f) if isinstance(f, list) else str(f))
    luna = pd.DataFrame(read_jsonl(os.path.join(REPO, "openai_judge", "outputs_gpt6luna.jsonl")))
    luna = luna[["record_id", "label"]].rename(columns={"label": "label_luna"})

    df = (gen.merge(j4, on="record_id", how="left", validate="one_to_one")
             .merge(j0, on="record_id", how="left", validate="one_to_one")
             .merge(luna, on="record_id", how="left", validate="one_to_one"))
    print("rows", len(df), "missing gemma label", df["label"].isna().sum(),
          "with luna label", df["label_luna"].notna().sum())
    print(df["label"].value_counts().to_dict())
    df.to_parquet(os.path.join(OUT, "responses.parquet"), index=False)
    pd.DataFrame(text_rows).to_parquet(os.path.join(OUT, "texts.parquet"), index=False)
    print("wrote", OUT)


if __name__ == "__main__":
    main()
