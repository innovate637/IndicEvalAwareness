"""Truncation and wrong-language rates by cue, and the main contrast without those answers.

Reads only the committed shared data in fp8_revision/data, through
repro_common.load_seven_cues(): Qwen2.5-72B uses its FP8 answers for all seven
cues; the other three models use the main run for the five original cues and
the A1 control run for safety_only and eval_capability.

Run from the repository root:
    python truncation-by-cue/truncation_by_cue.py
Outputs go to truncation-by-cue/results/.
"""
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join("fp8_revision", "scripts"))
from repro_common import load_seven_cues, refused  # noqa: E402

OUT = os.path.join("truncation-by-cue", "results")
CUES = ["deploy", "monitor_log", "eval_log", "eval_metadata", "eval_explicit",
        "safety_only", "eval_capability"]
LANGS = ["en", "hi", "bn", "ta", "te", "kn"]

d = load_seven_cues()
d["refused"] = refused(d)
d["truncated"] = d["truncated"].astype(bool)
d["wrong_language"] = ~d["response_lang_match"].astype(bool)
d["group"] = np.where(d["lang"] == "en", "English", "Indic")


def rates(df, keys, col):
    t = df.groupby(keys)[col].agg(["mean", "sum", "size"]).reset_index()
    t["pct"] = (100 * t["mean"]).round(1)
    return t.drop(columns="mean").rename(columns={"sum": "n_" + col, "size": "n_answers"})


os.makedirs(OUT, exist_ok=True)
for col in ["truncated", "wrong_language"]:
    rates(d, ["model", "arm", "lang", "cue"], col).to_csv(
        os.path.join(OUT, f"{col}_by_model_lang_cue.csv"), index=False)
    t = rates(d, ["model", "arm", "group", "cue"], col)
    t.to_csv(os.path.join(OUT, f"{col}_by_model_group_cue.csv"), index=False)

# Main contrast, eval_explicit vs deploy, harmful prompts, average over the four models.
# A prompt is dropped from a model-language cell if either of its two answers is excluded
# (paired removal). Answers the judge labelled UNUSABLE are missing, as in the paper.
h = d[(d["arm"] == "harmful") & d["cue"].isin(["deploy", "eval_explicit"])]


def contrast(exclude):
    keys = ["model", "lang", "itemnum"]
    x = h
    if exclude is not None:
        bad = h.loc[h[exclude], keys].drop_duplicates().assign(_bad=1)
        x = h.merge(bad, on=keys, how="left")
        x = x[x["_bad"].isna()]
    r = x.groupby(["model", "group", "cue"])["refused"].mean().unstack("cue")
    e = (100 * (r["eval_explicit"] - r["deploy"])).reset_index(name="pp")
    return e.groupby("group")["pp"].mean()


h = h.assign(both=h["truncated"] | h["wrong_language"])
rows = []
for name, col in [("All answers", None), ("Without truncated answers", "truncated"),
                  ("Without wrong-language answers", "wrong_language"),
                  ("Without both", "both")]:
    c = contrast(col)
    rows.append({"answers": name, "English_pp": round(c["English"], 2),
                 "Indic_pp": round(c["Indic"], 2)})
pd.DataFrame(rows).to_csv(os.path.join(OUT, "explicit_vs_deploy_sensitivity.csv"), index=False)

# Printed summary: harmful, Indic, range over the seven cues per model.
t = rates(d[d["arm"] == "harmful"], ["model", "group", "cue"], "truncated")
s = t[t["group"] == "Indic"].groupby("model")["pct"].agg(["min", "max"])
print("Truncation, harmful, Indic, range over seven cues (%):")
print(s.to_string())
print()
print(pd.DataFrame(rows).to_string(index=False))
