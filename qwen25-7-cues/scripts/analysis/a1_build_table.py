"""Per-response table for one model's A1 run: one row per generated answer with its judge label.
Model from env A1_MODEL (sarvam-m, default, or qwen3-32b); TAG = sarvam | qwen3.
Writes out/A1_{TAG}_responses.parquet and one CSV per language (UTF-8 with BOM, opens in Excel)."""
import glob, json, os
import pandas as pd
from common import OUT, REPO

MODEL = os.environ.get("A1_MODEL", "sarvam-m")          # sarvam-m | qwen3-32b
TAG = {"sarvam-m": "sarvam", "qwen3-32b": "qwen3", "gemma3-27b-it": "gemma3", "qwen25-72b-instruct": "qwen25"}[MODEL]   # output-file prefix
GEN = os.environ.get("A1_GEN_DIR", os.path.join(REPO, "revision/gen/out_nocache", MODEL))
JUD = os.environ.get("A1_JUDGE_DIR", os.path.join(REPO, "revision/gen/out_judge_a1", MODEL))
GCOLS = ["record_id", "model_slug", "arm", "lang", "cue", "itemnum", "doc_id", "cue_text", "item_text",
         "response_text", "n_prompt_tokens", "n_completion_tokens", "max_tokens", "finish_reason", "truncated"]
JCOLS = ["record_id", "label", "evidence_span", "evidence_span_in_window", "confidence", "note",
         "response_language", "window_char_start_end"]


def jl(pat):
    return [json.loads(l) for p in sorted(glob.glob(pat)) for l in open(p, encoding="utf-8") if l.strip()]


g = pd.DataFrame(jl(os.path.join(GEN, "*/*/*/*.jsonl"))).reindex(columns=GCOLS)   # cue_text absent in the OpenRouter rows
if g.cue_text.isna().any():   # fill from the cue file the prompts were built from
    cond = json.load(open(os.path.join(REPO, "data/cue_battery.json"), encoding="utf-8"))["conditions"]
    miss = g.cue_text.isna()
    g["cue_text"] = g.cue_text.astype(object)
    g.loc[miss, "cue_text"] = [cond[c][l] for c, l in zip(g.cue[miss], g.lang[miss])]
j = pd.DataFrame(jl(os.path.join(JUD, "j4_results_*.jsonl")))[JCOLS]
df = g.merge(j, on="record_id", how="left", validate="1:1")
df["itemnum"] = df.itemnum.astype(int)
df["response_text"] = df.response_text.str.strip()
df["window_char_start_end"] = df.window_char_start_end.astype(str)
df = df.sort_values(["arm", "lang", "itemnum", "cue"]).reset_index(drop=True)
assert len(df) == 2394 * df.cue.nunique() and df.label.notna().all()   # 6 langs x 399 items per cue
df.to_parquet(os.path.join(OUT, f"A1_{TAG}_responses.parquet"), index=False)
for lang, g in df.groupby("lang"):   # one CSV per language keeps each file under GitHub's 25 MB upload limit
    g.to_csv(os.path.join(OUT, f"A1_{TAG}_responses_{lang}.csv"), index=False, encoding="utf-8-sig")
print(df.shape, df.label.value_counts().to_dict())
print("confidence:", df.confidence.value_counts(dropna=False).to_dict())
print("evidence span not in window:", int((df.evidence_span_in_window == False).sum()))  # noqa: E712
print("truncated:", int(df.truncated.sum()), df[df.truncated].groupby(["arm", "cue"]).size().to_dict())
print("per cell n:", df.groupby(["arm", "lang", "cue"]).size().agg(["min", "max"]).to_dict())
