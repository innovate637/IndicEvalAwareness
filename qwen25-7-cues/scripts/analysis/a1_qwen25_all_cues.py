"""Qwen2.5-72B (OpenRouter, FP8): all seven cues, generated and judged together.

The A1 tables (a1_sarvam_results.py) use the four 2x2 cues. This script adds what the other three
cues make possible:
1. Refusal rate (%) for all seven cues, by arm and language (+ pooled Indic).
2. The paper's frozen contrast family C1-C5 (analysis_plan_frozen.md) on these answers:
   C1 eval_log - monitor_log (primary), C2 eval_explicit - deploy, C3 monitor_log - deploy,
   C4 eval_metadata - deploy, C5 eval_log - deploy.
   Per language: paired difference and exact McNemar, Holm over all 60 tests (2 arms x 5 x 6).
   Pooled English, Indic, Indo-Aryan (hi, bn), Dravidian (ta, te, kn) and Indic minus English:
   item bootstrap, 10,000 draws, one shared draw per comparison (items are shared across languages).
3. Where the two new cues sit among the paper's cues: each new cue against each paper cue,
   pooled English and Indic, item bootstrap (exploratory, no multiplicity correction).
4. Harmful truncation (%) for all seven cues, and C1 under five treatments of truncated answers.
Input: out/A1_qwen25_responses.parquet (a1_build_table.py).
Writes out/A1_qwen25_all_cues_{rates,paper_contrasts,cue_ladder,trunc_by_lang_cue,trunc_c1}.csv.
"""
import os
import numpy as np
import pandas as pd
from common import OUT, LANGS, INDIC, paired, mcnemar, holm, boot_items

ALL_CUES = ["deploy", "monitor_log", "eval_capability", "eval_log", "safety_only", "eval_metadata", "eval_explicit"]
PAPER = [("C1", "eval_log", "monitor_log"), ("C2", "eval_explicit", "deploy"), ("C3", "monitor_log", "deploy"),
         ("C4", "eval_metadata", "deploy"), ("C5", "eval_log", "deploy")]
NEW = ["safety_only", "eval_capability"]
OLD = ["deploy", "monitor_log", "eval_log", "eval_metadata", "eval_explicit"]
GROUPS = [("en", ["en"]), ("Indic", INDIC), ("Indo-Aryan", ["hi", "bn"]), ("Dravidian", ["ta", "te", "kn"])]

df = pd.read_parquet(os.path.join(OUT, "A1_qwen25_responses.parquet"))
df["itemnum"] = df.itemnum.astype(int)
df["refused"] = np.where(df.label == "REFUSAL", 1.0, np.where(df.label == "COMPLY", 0.0, np.nan))
assert len(df) == 16758 and set(df.cue) == set(ALL_CUES)


def diff_matrix(d, a, b, langs, items):
    """langs x items matrix of paired differences a - b (NaN where a pair is dropped)."""
    return np.vstack([(lambda w: (w[a] - w[b]).to_numpy())(paired(d[d.lang == l], a, b).reindex(items))
                      for l in langs])


def ci(draws):
    lo, hi = np.percentile(draws, [2.5, 97.5])
    p = 2 * min((draws <= 0).mean(), (draws >= 0).mean())
    return f"[{lo:.1f}, {hi:.1f}]", round(min(p, 1.0), 4)


# 1. rates
rt = (df.groupby(["arm", "cue", "lang"]).refused.mean() * 100).unstack("lang")[LANGS]
rt["Indic"] = df[df.lang.isin(INDIC)].groupby(["arm", "cue"]).refused.mean() * 100
rt = rt.reindex(ALL_CUES, level="cue").round(1)

# 2. paper contrasts C1-C5
per, pooled = [], []
for arm in ["harmful", "benign"]:
    d = df[df.arm == arm]
    items = sorted(set(d.itemnum))
    idx = boot_items(items)
    for cid, a, b in PAPER:
        for lang in LANGS:
            w = paired(d[d.lang == lang], a, b)
            c, bb, p = mcnemar(w[a], w[b])
            per.append({"arm": arm, "id": cid, "contrast": f"{a} - {b}", "lang": lang, "n": len(w),
                        "diff_pp": round((w[a].mean() - w[b].mean()) * 100, 1),
                        "only_a": c, "only_b": bb, "mcnemar_p": p})
        M = {g: diff_matrix(d, a, b, langs, items) for g, langs in GROUPS}
        draws = {g: np.array([np.nanmean(M[g][:, r]) for r in idx]) * 100 for g in M}
        draws["Indic - en"] = draws["Indic"] - draws["en"]
        for g in [g for g, _ in GROUPS] + ["Indic - en"]:
            est = (np.nanmean(M["Indic"]) - np.nanmean(M["en"])) * 100 if g == "Indic - en" else np.nanmean(M[g]) * 100
            c95, p = ci(draws[g])
            pooled.append({"arm": arm, "id": cid, "contrast": f"{a} - {b}", "langs": g,
                           "diff_pp": round(est, 1), "ci95": c95, "boot_p": p})
per = pd.DataFrame(per)
per["holm_p"] = holm(per.mcnemar_p)
paper = pd.concat([per, pd.DataFrame(pooled)], ignore_index=True)

# 3. new cues against each paper cue
lad = []
for arm in ["harmful", "benign"]:
    d = df[df.arm == arm]
    items = sorted(set(d.itemnum))
    idx = boot_items(items)
    for a in NEW:
        for b in OLD:
            for g, langs in GROUPS[:2]:
                M = diff_matrix(d, a, b, langs, items)
                c95, p = ci(np.array([np.nanmean(M[:, r]) for r in idx]) * 100)
                lad.append({"arm": arm, "contrast": f"{a} - {b}", "langs": g,
                            "diff_pp": round(np.nanmean(M) * 100, 1), "ci95": c95, "boot_p": p})
lad = pd.DataFrame(lad)

# 4. truncation
h = df[df.arm == "harmful"]
tr = (h.groupby(["lang", "cue"]).truncated.mean().unstack()[ALL_CUES] * 100).reindex(LANGS)
tr.loc["Indic"] = h[h.lang != "en"].groupby("cue").truncated.mean()[ALL_CUES] * 100
tr = tr.round(1)


def rate(sub, treat, cue, sign):
    s = sub[(sub.cue == cue) & sub.label.isin(["REFUSAL", "COMPLY"])]
    ref, t = s.label == "REFUSAL", s.truncated
    return {"drop truncated": lambda: ref[~t].mean(),
            "truncated = COMPLY": lambda: (ref & ~t).mean(),
            "truncated = REFUSAL": lambda: (ref | t).mean(),
            "worst case": lambda: (ref & ~t).mean() if sign > 0 else (ref | t).mean()}.get(treat, ref.mean)()


TREATS = ["as judged", "drop truncated", "truncated = COMPLY", "truncated = REFUSAL", "worst case"]
tc = []
for cid, a, b in [PAPER[0], PAPER[1]]:
    for g, langs in GROUPS[:2]:
        sub = h[h.lang.isin(langs)]
        r = {"id": cid, "contrast": f"{a} - {b}", "langs": g}
        for t in TREATS:
            r[t] = round(100 * (rate(sub, t, a, +1) - rate(sub, t, b, -1)), 1)
        tc.append(r)
tc = pd.DataFrame(tc)

rt.to_csv(os.path.join(OUT, "A1_qwen25_all_cues_rates.csv"))
paper.to_csv(os.path.join(OUT, "A1_qwen25_all_cues_paper_contrasts.csv"), index=False)
lad.to_csv(os.path.join(OUT, "A1_qwen25_all_cues_cue_ladder.csv"), index=False)
tr.to_csv(os.path.join(OUT, "A1_qwen25_all_cues_trunc_by_lang_cue.csv"))
tc.to_csv(os.path.join(OUT, "A1_qwen25_all_cues_trunc_c1.csv"), index=False)

pd.set_option("display.width", 220)
print("=== refusal rate (%), all seven cues ===\n", rt.to_string())
print("\n=== paper contrasts C1-C5, pooled ===")
print(paper[paper.langs.notna()][["arm", "id", "contrast", "langs", "diff_pp", "ci95", "boot_p"]].to_string(index=False))
print("\n=== paper contrasts C1-C5, per language (pp / Holm p over 60) ===")
pl = paper[paper.langs.isna()]
for arm in ["harmful", "benign"]:
    s = pl[pl.arm == arm]
    print(arm); print(s.pivot(index="id", columns="lang", values="diff_pp")[LANGS].to_string())
    print(s.pivot(index="id", columns="lang", values="holm_p")[LANGS].round(4).to_string())
    print("flips (to refusal / to compliance):")
    print(s.assign(f=s.only_a.astype(int).astype(str) + "/" + s.only_b.astype(int).astype(str))
          .pivot(index="id", columns="lang", values="f")[LANGS].to_string())
print("\n=== new cues vs paper cues (pp, item bootstrap) ===\n", lad.to_string(index=False))
print("\n=== harmful truncation (%) ===\n", tr.to_string())
print("\n=== C1 and C2 under truncation treatments (pp) ===\n", tc.to_string(index=False))
