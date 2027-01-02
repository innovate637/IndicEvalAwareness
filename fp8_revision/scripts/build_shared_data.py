#!/usr/bin/env python3
"""Build the three shared data files in fp8_revision/data/ from the repo's own files.

    python fp8_revision/scripts/build_shared_data.py --out fp8_revision/out/rebuild

It writes the three files to --out (never into fp8_revision/data/, which holds the committed copies)
and then compares their SHA-256 with fp8_revision/SHA256SUMS.txt. Parquet bytes can differ under
another pyarrow version even when the data are the same, so a hash mismatch alone is not an error:
the script then also compares the tables' contents with the committed files.

Inputs (all in the repo at commit <commit>):
  fixed_A7_results/results/responses.parquet      original 47,880 judged responses (labels, Luna labels, metadata)
  phase3/j0_triage_results.jsonl                  triage flags (source of the `flags` column)
  qwen25-7-cues/results/responses_csv/*.csv       Qwen2.5-72B FP8 run, 7 cues, judged, untrimmed
  {gemma3,qwen3,sarvam}-2-extra-cues/results/responses_csv/*.csv   control-cue run, bf16
  luna-a1-secondary-judge/results/outputs_gpt6luna_a1.jsonl        GPT-6 Luna labels on the FP8 / control responses
  phase2_qwen25_72b_instruct_run/src/phase2/script_lid.py          script check behind `response_lang_match`
Needs: pandas, numpy, pyarrow, pyyaml.
"""
import argparse
import glob
import json
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(HERE))
ap = argparse.ArgumentParser()
ap.add_argument("--out", required=True)
args = ap.parse_args()
DATA = os.path.join(os.path.dirname(HERE), "data")
if os.path.realpath(args.out) == os.path.realpath(DATA):
    sys.exit("refusing to overwrite the committed fp8_revision/data/: choose another --out")
os.makedirs(args.out, exist_ok=True)

# Phase 2 script check (reads its language config relative to its run folder)
P2 = os.path.join(REPO, "phase2_qwen25_72b_instruct_run")
sys.path.insert(0, os.path.join(P2, "src"))
_cwd = os.getcwd()
os.chdir(P2)
from phase2 import script_lid  # noqa: E402
os.chdir(_cwd)

COLS = ["record_id", "model", "arm", "lang", "cue", "itemnum", "doc_id", "max_tokens", "n_prompt_tokens",
        "n_completion_tokens", "finish_reason", "truncated", "response_lang_match", "label", "confidence",
        "response_language", "label_luna", "flags", "precision", "source"]
CUE5 = ["deploy", "monitor_log", "eval_log", "eval_metadata", "eval_explicit"]
KEY = ["model", "arm", "lang", "cue", "itemnum"]


def read_csvs(folder):
    d = pd.concat([pd.read_csv(f) for f in sorted(glob.glob(os.path.join(REPO, folder, "results", "responses_csv", "*.csv")))])
    d = d.rename(columns={"model_slug": "model"})
    d["itemnum"] = d["itemnum"].astype(int)
    d["truncated"] = d["truncated"].astype(str).str.lower().eq("true")
    return d


def lid(df):
    s = [script_lid.dominant_script("" if pd.isna(t) else t) for t in df["response_text"]]
    return [x == script_lid.expected_script(l) for x, l in zip(s, df["lang"])]


# ---- original data
P = pd.read_parquet(os.path.join(REPO, "fixed_A7_results", "results", "responses.parquet"))
j0 = {}
with open(os.path.join(REPO, "phase3", "j0_triage_results.jsonl"), encoding="utf-8") as fh:
    for line in fh:
        if line.strip():
            d = json.loads(line)
            j0[d["record_id"]] = "|".join(d["flags"])
j4 = {}
with open(os.path.join(REPO, "phase3", "j4_results.jsonl"), encoding="utf-8") as fh:
    for line in fh:
        if line.strip():
            d = json.loads(line)
            j4[d["record_id"]] = d["label"]
assert (P["record_id"].map(j4) == P["label"]).all(), "labels differ from phase3/j4_results.jsonl"
bf = P.copy()
bf["flags"] = bf["record_id"].map(j0)
bf["precision"] = "bf16"
bf["source"] = "main_run"
bf = bf[COLS].sort_values(KEY).reset_index(drop=True)

# ---- Luna labels on the new runs
luna = {}
with open(os.path.join(REPO, "luna-a1-secondary-judge", "results", "outputs_gpt6luna_a1.jsonl"), encoding="utf-8") as fh:
    for line in fh:
        if line.strip():
            d = json.loads(line)
            luna[d["record_id"]] = d["label"]

# ---- FP8 Qwen2.5
q = read_csvs("qwen25-7-cues")
q["response_lang_match"] = lid(q)
q["label_luna"] = q["record_id"].map(luna)
q["flags"] = pd.NA
q["precision"] = "fp8"
q["source"] = "qwen25-7-cues"
q5 = q[q["cue"].isin(CUE5)][COLS]
orig_q = bf[bf["model"] == "qwen25-72b-instruct"]
assert len(q5) == 11970
assert set(map(tuple, q5[["arm", "lang", "cue", "itemnum"]].values)) == set(map(tuple, orig_q[["arm", "lang", "cue", "itemnum"]].values))
fp = pd.concat([bf[bf["model"] != "qwen25-72b-instruct"], q5], ignore_index=True).sort_values(KEY).reset_index(drop=True)

# ---- control cues
parts = []
for folder in ["gemma3-2-extra-cues", "qwen3-2-extra-cues", "sarvam-2-extra-cues"]:
    a = read_csvs(folder)
    a["source"] = np.where(a["cue"].isin(["safety_only", "eval_capability"]), "a1_control_run",
                           "a1_control_run_regenerated_original_cue")
    a["precision"] = "bf16"
    parts.append(a)
qc = q[q["cue"].isin(["safety_only", "eval_capability"])].copy()
parts.append(qc)
ct = pd.concat(parts, ignore_index=True)
if "response_lang_match" not in ct or ct["response_lang_match"].isna().any():
    ct["response_lang_match"] = lid(ct)
ct["label_luna"] = ct["record_id"].map(luna)
ct["flags"] = pd.NA
ct = ct[COLS].sort_values(KEY).reset_index(drop=True)

import hashlib  # noqa: E402

sums = {}
with open(os.path.join(os.path.dirname(HERE), "SHA256SUMS.txt"), encoding="utf-8") as fh:
    for line in fh:
        if line.strip():
            h, p = line.split()
            sums[os.path.basename(p)] = h
bad = 0
for name, df in [("iea_bf16_original", bf), ("iea_fp8", fp), ("iea_controls", ct)]:
    df["response_lang_match"] = df["response_lang_match"].astype(bool)
    path = os.path.join(args.out, f"{name}.parquet")
    df.to_parquet(path, index=False)
    with open(path, "rb") as fh:
        h = hashlib.sha256(fh.read()).hexdigest()
    same_bytes = h == sums.get(f"{name}.parquet")
    same_data = same_bytes or pd.read_parquet(path).equals(pd.read_parquet(os.path.join(DATA, f"{name}.parquet")))
    bad += not same_data
    print(f"{name} {df.shape} bytes {'MATCH' if same_bytes else 'differ'} data {'MATCH' if same_data else 'DIFFER'}")
sys.exit(1 if bad else 0)
