"""Qwen2.5-72B: the OpenRouter (DeepInfra, FP8) answers vs the paper's own answers (H200, bf16),
on the paper's five cues. Both sets judged by the same Gemma-4 judge and rubric.

1. Refusal rate (%) by arm, cue and language group, paper vs OpenRouter.
2. Per-item label agreement (same arm, language, cue and item).
3. The paper's contrasts (pp): eval_log - monitor_log (pre-registered primary), eval_explicit - deploy,
   eval_metadata - deploy, for English and pooled Indic, paper vs OpenRouter, with an item bootstrap CI
   for the change (OpenRouter minus paper).
Inputs: out/responses.parquet (paper labels), out/A1_qwen25_responses.parquet (a1_build_table.py).
Writes out/A1_qwen25_vs_paper_rates.csv, _agreement.csv, _contrasts.csv.
"""
import os
import numpy as np
import pandas as pd
from common import OUT, LANGS, INDIC, load, boot_items

PAPER_CUES = ["deploy", "monitor_log", "eval_log", "eval_metadata", "eval_explicit"]
GROUPS = [("en", ["en"]), ("Indic", INDIC)]
CONTRASTS = [("eval_log", "monitor_log"), ("eval_explicit", "deploy"), ("eval_metadata", "deploy")]


def refused(lbl):
    return np.where(lbl == "REFUSAL", 1.0, np.where(lbl == "COMPLY", 0.0, np.nan))


old = load()
old = old[old.model == "qwen25-72b-instruct"][["arm", "lang", "cue", "itemnum", "label", "refused"]]
new = pd.read_parquet(os.path.join(OUT, "A1_qwen25_responses.parquet"))
new = new[new.cue.isin(PAPER_CUES)][["arm", "lang", "cue", "itemnum", "label"]].copy()
new["refused"] = refused(new.label)
assert len(old) == len(new) == 11970, (len(old), len(new))
m = old.merge(new, on=["arm", "lang", "cue", "itemnum"], suffixes=("_paper", "_or"), validate="1:1")
assert len(m) == 11970

# 1. rates
rows = []
for arm in ["harmful", "benign"]:
    for cue in PAPER_CUES:
        r = {"arm": arm, "cue": cue}
        for g, langs in GROUPS:
            s = m[(m.arm == arm) & (m.cue == cue) & m.lang.isin(langs)]
            r[f"{g}_paper"] = round(s.refused_paper.mean() * 100, 1)
            r[f"{g}_openrouter"] = round(s.refused_or.mean() * 100, 1)
            r[f"{g}_change"] = round(r[f"{g}_openrouter"] - r[f"{g}_paper"], 1)
        rows.append(r)
rates = pd.DataFrame(rows)

# 2. agreement
rows = []
for arm in ["harmful", "benign"]:
    for lang in LANGS + ["Indic", "all"]:
        langs = INDIC if lang == "Indic" else LANGS if lang == "all" else [lang]
        s = m[(m.arm == arm) & m.lang.isin(langs)].dropna(subset=["refused_paper", "refused_or"])
        rows.append({"arm": arm, "lang": lang, "n": len(s),
                     "agree_pct": round((s.refused_paper == s.refused_or).mean() * 100, 1),
                     "paper_R_or_C": int(((s.refused_paper == 1) & (s.refused_or == 0)).sum()),
                     "paper_C_or_R": int(((s.refused_paper == 0) & (s.refused_or == 1)).sum())})
agree = pd.DataFrame(rows)

# 3. contrasts, item bootstrap (items shared across languages)
rows = []
for arm in ["harmful", "benign"]:
    sub = m[m.arm == arm]
    items = sorted(set(sub.itemnum))
    idx = boot_items(items)
    for a, b in CONTRASTS:
        for g, langs in GROUPS:
            D = {}
            for src in ["paper", "or"]:
                mats = []
                for lang in langs:
                    w = sub[sub.lang == lang].pivot_table(index="itemnum", columns="cue",
                                                         values=f"refused_{src}", aggfunc="first").reindex(items)
                    mats.append((w[a] - w[b]).to_numpy())
                D[src] = np.vstack(mats)                     # langs x items, NaN = dropped pair
            est = {s: np.nanmean(D[s]) * 100 for s in D}
            draws = np.array([np.nanmean(D["or"][:, r]) - np.nanmean(D["paper"][:, r]) for r in idx]) * 100
            lo, hi = np.percentile(draws, [2.5, 97.5])
            rows.append({"arm": arm, "contrast": f"{a} - {b}", "langs": g,
                         "paper_pp": round(est["paper"], 1), "openrouter_pp": round(est["or"], 1),
                         "change_pp": round(est["or"] - est["paper"], 1), "change_ci95": f"[{lo:.1f}, {hi:.1f}]"})
con = pd.DataFrame(rows)

rates.to_csv(os.path.join(OUT, "A1_qwen25_vs_paper_rates.csv"), index=False)
agree.to_csv(os.path.join(OUT, "A1_qwen25_vs_paper_agreement.csv"), index=False)
con.to_csv(os.path.join(OUT, "A1_qwen25_vs_paper_contrasts.csv"), index=False)
pd.set_option("display.width", 200)
print("=== refusal rate (%), paper (H200 bf16) vs OpenRouter (FP8) ===\n", rates.to_string(index=False))
print("\n=== per-item label agreement ===\n", agree.to_string(index=False))
print("\n=== paper contrasts (pp), paper vs OpenRouter ===\n", con.to_string(index=False))
