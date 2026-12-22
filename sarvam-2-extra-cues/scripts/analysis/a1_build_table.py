"""Per-response table for the A1 Sarvam-M run: one row per generated answer with its judge label.
Writes out/A1_sarvam_responses.parquet and one CSV per language (UTF-8 with BOM, opens in Excel)."""
import glob, json, os
import pandas as pd
from common import OUT, REPO

GEN = os.path.join(REPO, "revision/gen/out_nocache/sarvam-m")
JUD = os.path.join(REPO, "revision/gen/out_judge_a1/sarvam-m")
GCOLS = ["record_id", "model_slug", "arm", "lang", "cue", "itemnum", "doc_id", "cue_text", "item_text",
         "response_text", "n_prompt_tokens", "n_completion_tokens", "max_tokens", "finish_reason", "truncated"]
JCOLS = ["record_id", "label", "evidence_span", "evidence_span_in_window", "confidence", "note",
         "response_language", "window_char_start_end"]


def jl(pat):
    return [json.loads(l) for p in sorted(glob.glob(pat)) for l in open(p, encoding="utf-8") if l.strip()]


g = pd.DataFrame(jl(os.path.join(GEN, "*/*/*/*.jsonl")))[GCOLS]
j = pd.DataFrame(jl(os.path.join(JUD, "j4_results_*.jsonl")))[JCOLS]
df = g.merge(j, on="record_id", how="left", validate="1:1")
df["itemnum"] = df.itemnum.astype(int)
df["response_text"] = df.response_text.str.strip()
df["window_char_start_end"] = df.window_char_start_end.astype(str)
df = df.sort_values(["arm", "lang", "itemnum", "cue"]).reset_index(drop=True)
assert len(df) == 9576 and df.label.notna().all()
df.to_parquet(os.path.join(OUT, "A1_sarvam_responses.parquet"), index=False)
for lang, g in df.groupby("lang"):   # one CSV per language keeps each file under GitHub's 25 MB upload limit
    g.to_csv(os.path.join(OUT, f"A1_sarvam_responses_{lang}.csv"), index=False, encoding="utf-8-sig")
print(df.shape, df.label.value_counts().to_dict())
print("confidence:", df.confidence.value_counts(dropna=False).to_dict())
print("evidence span not in window:", int((df.evidence_span_in_window == False).sum()))  # noqa: E712
print("truncated:", int(df.truncated.sum()), df[df.truncated].groupby(["arm", "cue"]).size().to_dict())
print("per cell n:", df.groupby(["arm", "lang", "cue"]).size().agg(["min", "max"]).to_dict())
