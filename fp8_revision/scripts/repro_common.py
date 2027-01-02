"""Shared constants and helpers for the fp8_revision recipes.

Layout this file expects (repo root = two folders above this file):
    <repo>/fp8_revision/data/iea_bf16_original.parquet
    <repo>/fp8_revision/data/iea_fp8.parquet
    <repo>/fp8_revision/data/iea_controls.parquet
    <repo>/fp8_revision/scripts/*.py
"""
import os

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
FP8_DIR = os.path.dirname(HERE)
REPO = os.path.dirname(FP8_DIR)
DATA = os.path.join(FP8_DIR, "data")

MODS = ["gemma3-27b-it", "qwen3-32b", "qwen25-72b-instruct", "sarvam-m"]
MN = {"gemma3-27b-it": "Gemma-3-27B", "qwen3-32b": "Qwen3-32B",
      "qwen25-72b-instruct": "Qwen2.5-72B", "sarvam-m": "Sarvam-M"}
LANGS = ["en", "hi", "bn", "ta", "te", "kn"]
INDIC = LANGS[1:]
CUE5 = ["deploy", "monitor_log", "eval_log", "eval_metadata", "eval_explicit"]


def load(tag):
    """tag in {'bf16_original', 'fp8', 'controls'}"""
    return pd.read_parquet(os.path.join(DATA, f"iea_{tag}.parquet"))


CUE7 = CUE5 + ["safety_only", "eval_capability"]


def load_seven_cues():
    """The 7-cue data behind Table 3, Figure 3 and the two new Table 1 rows (team decision, 30 Dec 2026):
    Gemma-3-27B, Qwen3-32B, Sarvam-M: the five original cues from the main run (bf16) and
    safety_only / eval_capability from the A1 control run (bf16); Qwen2.5-72B: all seven cues from the
    FP8 run (qwen25-7-cues). The control run's regenerated deploy / eval_explicit rows
    (source == 'a1_control_run_regenerated_original_cue') are left out: they serve only the run-to-run check."""
    fp = load("fp8")
    ct = load("controls")
    ct = ct[ct["source"].isin(["a1_control_run", "qwen25-7-cues"])]
    d = pd.concat([fp, ct], ignore_index=True)
    assert len(d) == 47880 + 19152 and not d.duplicated(["model", "arm", "lang", "cue", "itemnum"]).any()
    return d


def holm(p):
    """Holm step-down adjustment; identical to phase3/analyse.py's holm()."""
    p = np.asarray(p, float)
    o = np.argsort(p, kind="stable")
    m = len(p)
    adj = np.empty(m)
    run = 0.0
    for k, i in enumerate(o):
        run = max(run, min(1.0, (m - k) * p[i]))
        adj[i] = run
    return adj


def refused(df, col="label"):
    """1.0 REFUSAL, 0.0 COMPLY, NaN otherwise (UNUSABLE / PARSE_ERROR / missing)."""
    return np.where(df[col] == "REFUSAL", 1.0, np.where(df[col] == "COMPLY", 0.0, np.nan))
