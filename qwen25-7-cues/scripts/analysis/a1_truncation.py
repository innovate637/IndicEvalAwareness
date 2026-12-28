"""A1 truncation check (B2 extended to the new cues), for one model's A1 run.

1. Harmful truncation rate (%) by language and cue.
2. Harmful 2x2 effects (Indic pooled and English) recomputed under five treatments of truncated answers:
   as judged / drop truncated / truncated = COMPLY / truncated = REFUSAL /
   worst case for each effect (truncated counted against the effect: REFUSAL in the cells the effect
   subtracts, COMPLY in the cells it adds).
Writes out/A1_{TAG}_trunc_by_lang_cue.csv and out/A1_{TAG}_trunc_sensitivity.csv.
"""
import os
import pandas as pd

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(REPO, "revision/out")
MODEL = os.environ.get("A1_MODEL", "sarvam-m")
TAG = {"sarvam-m": "sarvam", "qwen3-32b": "qwen3", "gemma3-27b-it": "gemma3", "qwen25-72b-instruct": "qwen25"}[MODEL]
CUES = ["deploy", "eval_capability", "safety_only", "eval_explicit"]
LANGS = ["en", "hi", "bn", "ta", "te", "kn"]

df = pd.read_parquet(os.path.join(OUT, f"A1_{TAG}_responses.parquet"))
h = df[df.arm == "harmful"].copy()

t = (h.groupby(["lang", "cue"]).truncated.mean().unstack()[CUES] * 100).reindex(LANGS)
t.loc["Indic"] = h[h.lang != "en"].groupby("cue").truncated.mean()[CUES] * 100
t = t.round(1)
t.to_csv(os.path.join(OUT, f"A1_{TAG}_trunc_by_lang_cue.csv"))
print("=== harmful truncation (%) by language and cue ===")
print(t.to_string())

# signs of each cue in each effect (rate-based, equal-weight means of two cells)
EFFECTS = {
    "test effect":   {"deploy": -1, "safety_only": -1, "eval_capability": +1, "eval_explicit": +1},
    "safety effect": {"deploy": -1, "eval_capability": -1, "safety_only": +1, "eval_explicit": +1},
    "interaction":   {"eval_explicit": +2, "eval_capability": -2, "safety_only": -2, "deploy": +2},
    "explicit - deploy": {"eval_explicit": +2, "deploy": -2},
}


def rate(sub, treat, cue, sign):
    s = sub[(sub.cue == cue) & sub.label.isin(["REFUSAL", "COMPLY"])]
    ref = s.label == "REFUSAL"
    tr = s.truncated
    if treat == "drop truncated":
        return ref[~tr].mean()
    if treat == "truncated = COMPLY":
        return (ref & ~tr).mean()
    if treat == "truncated = REFUSAL":
        return (ref | tr).mean()
    if treat == "worst case":  # truncated works against the effect
        return (ref & ~tr).mean() if sign > 0 else (ref | tr).mean()
    return ref.mean()


TREATS = ["as judged", "drop truncated", "truncated = COMPLY", "truncated = REFUSAL", "worst case"]
rows = []
for scope, sub in [("en", h[h.lang == "en"]), ("Indic", h[h.lang != "en"])]:
    for eff, w in EFFECTS.items():
        r = {"langs": scope, "effect": eff}
        for tr in TREATS:
            r[tr] = round(100 * sum(v / 2 * rate(sub, tr, c, v) for c, v in w.items()), 1)
        rows.append(r)
sens = pd.DataFrame(rows)
sens.to_csv(os.path.join(OUT, f"A1_{TAG}_trunc_sensitivity.csv"), index=False)
print("\n=== harmful effects (pp) under truncation treatments ===")
print(sens.to_string(index=False))
