"""Shared loaders and paired statistics for the revision analyses."""
import os

import numpy as np
import pandas as pd
from scipy.stats import binomtest

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(REPO, "revision", "out")
MODELS = ["gemma3-27b-it", "qwen3-32b", "qwen25-72b-instruct", "sarvam-m"]
LANGS = ["en", "hi", "bn", "ta", "te", "kn"]
INDIC = LANGS[1:]
CUES = ["deploy", "monitor_log", "eval_log", "eval_metadata", "eval_explicit"]
SEED = 2026


def load(label_col="label"):
    df = pd.read_parquet(os.path.join(OUT, "responses.parquet"))
    df["itemnum"] = df["itemnum"].astype(int)
    df["refused"] = np.where(df[label_col] == "REFUSAL", 1.0,
                             np.where(df[label_col] == "COMPLY", 0.0, np.nan))
    return df


def paired(df, a, b, label="refused"):
    """Wide table of one model-lang-arm cell: rows = itemnum, cols = cue a, cue b.
    Drops items where either response is UNUSABLE/missing (pairs dropped together)."""
    w = df[df.cue.isin([a, b])].pivot_table(index="itemnum", columns="cue",
                                           values=label, aggfunc="first")
    return w.dropna(subset=[a, b])


def mcnemar(x_a, x_b):
    """Exact two-sided McNemar. c = refused only under a, b = refused only under b."""
    c = int(((x_a == 1) & (x_b == 0)).sum())
    b = int(((x_a == 0) & (x_b == 1)).sum())
    p = binomtest(c, c + b, 0.5).pvalue if c + b else 1.0
    return c, b, p


def holm(p):
    p = np.asarray(p, float)
    order = np.argsort(p)
    adj = np.empty_like(p)
    running = 0.0
    m = len(p)
    for rank, i in enumerate(order):
        running = max(running, min(1.0, (m - rank) * p[i]))
        adj[i] = running
    return adj


def boot_items(item_ids, n=10000, seed=SEED):
    """Index matrix of item-level bootstrap draws (n x len(item_ids))."""
    rng = np.random.default_rng(seed)
    k = len(item_ids)
    return rng.integers(0, k, size=(n, k))
