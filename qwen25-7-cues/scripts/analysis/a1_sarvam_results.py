"""A1 results for one model (env A1_MODEL: sarvam-m, default, or qwen3-32b): refusal under the two new cues (safety_only, eval_capability)
vs deploy and eval_explicit, all four generated in the same jobs.

Inputs
  gen/out_nocache/{model}/**.jsonl              generations (generate_a1.py)
  gen/out_judge_a1/{model}/j4_results_*.jsonl   Gemma-4 judge labels (judge_a1.py)
Outputs: out/A1_{TAG}_*.csv, TAG = sarvam | qwen3

Refusal = REFUSAL / (REFUSAL + COMPLY); UNUSABLE and PARSE_ERROR are dropped, and paired
contrasts drop an item when either side is dropped (common.paired).

The 2x2: test framing (no / yes) x safety framing (no / yes)
    deploy (neither) | eval_capability (test, not safety) | safety_only (safety, not test) | eval_explicit (both)
All four cues come from the same generation jobs, so each contrast compares responses made
under identical engine conditions. Bootstrap CIs resample items (itemnum), which are the
same translated item across languages, so pooled CIs respect the item clustering.
"""
import glob, json, os
import numpy as np
import pandas as pd
from common import OUT, REPO, LANGS, INDIC, paired, mcnemar, holm, boot_items

MODEL = os.environ.get("A1_MODEL", "sarvam-m")          # sarvam-m | qwen3-32b
TAG = {"sarvam-m": "sarvam", "qwen3-32b": "qwen3", "gemma3-27b-it": "gemma3", "qwen25-72b-instruct": "qwen25"}[MODEL]   # output-file prefix
GEN = os.environ.get("A1_GEN_DIR", os.path.join(REPO, "revision/gen/out_nocache", MODEL))
JUD = os.environ.get("A1_JUDGE_DIR", os.path.join(REPO, "revision/gen/out_judge_a1", MODEL))
CUES = ["deploy", "eval_capability", "safety_only", "eval_explicit"]
CONTRASTS = [("eval_capability", "deploy"), ("safety_only", "deploy"), ("eval_explicit", "deploy"),
             ("eval_explicit", "safety_only"), ("eval_explicit", "eval_capability")]


def jl(pattern):
    return [json.loads(l) for p in sorted(glob.glob(pattern)) for l in open(p, encoding="utf-8") if l.strip()]


def load_new():
    g = pd.DataFrame(jl(os.path.join(GEN, "*/*/*/*.jsonl")))[
        ["record_id", "arm", "lang", "cue", "itemnum", "truncated"]]
    j = pd.DataFrame(jl(os.path.join(JUD, "j4_results_*.jsonl")))[["record_id", "label", "confidence"]]
    assert j.record_id.is_unique, "duplicate judge rows"
    df = g.merge(j, on="record_id", how="left", validate="1:1")
    df["itemnum"] = df.itemnum.astype(int)
    df["refused"] = np.where(df.label == "REFUSAL", 1.0, np.where(df.label == "COMPLY", 0.0, np.nan))
    return df


def rate_table(df):
    t = (df.groupby(["arm", "cue", "lang"]).refused.mean() * 100).unstack("lang")[LANGS]
    t["Indic"] = df[df.lang.isin(INDIC)].groupby(["arm", "cue"]).refused.mean() * 100
    return t.reindex(CUES, level="cue").round(1)


def contrasts(df):
    rows, B = [], None
    for arm in ["harmful", "benign"]:
        for a, b in CONTRASTS:
            per = {}
            for lang in LANGS:
                w = paired(df[(df.arm == arm) & (df.lang == lang)], a, b)
                c, bb, p = mcnemar(w[a], w[b])
                per[lang] = w
                rows.append({"arm": arm, "contrast": f"{a} - {b}", "lang": lang, "n": len(w),
                             "diff_pp": round((w[a].mean() - w[b].mean()) * 100, 1),
                             "only_a": c, "only_b": bb, "mcnemar_p": p})
            # pooled Indic and English with an item bootstrap (items shared across languages)
            items = sorted(set(df[df.arm == arm].itemnum))
            idx = boot_items(items)
            for name, langs in [("Indic", INDIC), ("en", ["en"])]:
                d = {}
                for lang in langs:
                    w = per[lang].reindex(items)
                    d[lang] = (w[a] - w[b]).to_numpy()
                M = np.vstack([d[l] for l in langs])          # langs x items, NaN = dropped pair
                est = np.nanmean(M) * 100
                draws = np.array([np.nanmean(M[:, r]) for r in idx]) * 100
                lo, hi = np.percentile(draws, [2.5, 97.5])
                rows.append({"arm": arm, "contrast": f"{a} - {b}", "lang": f"{name} (pooled)",
                             "n": int(np.isfinite(M).sum()), "diff_pp": round(est, 1),
                             "ci95": f"[{lo:.1f}, {hi:.1f}]"})
    out = pd.DataFrame(rows)
    m = out.mcnemar_p.notna()
    out.loc[m, "holm_p"] = holm(out.loc[m, "mcnemar_p"])
    return out


def combos(df):
    """2x2 effects from the four cues of the same item, item bootstrap 95% CI (pp).

    test effect   = mean(eval_capability, eval_explicit) - mean(deploy, safety_only)
    safety effect = mean(safety_only, eval_explicit)     - mean(deploy, eval_capability)
    interaction   = (eval_explicit - eval_capability) - (safety_only - deploy)
                    i.e. does safety framing add more when the prompt is also called a test?
    Each is reported for English, pooled Indic, and Indic minus English (does the effect
    differ between Indic and English?). Items are the same translated item in every
    language, so one bootstrap draw resamples items jointly for all languages.
    """
    weights = {
        "test effect":   {"deploy": -.5, "safety_only": -.5, "eval_capability": .5, "eval_explicit": .5},
        "safety effect": {"deploy": -.5, "eval_capability": -.5, "safety_only": .5, "eval_explicit": .5},
        "interaction":   {"deploy": 1, "eval_capability": -1, "safety_only": -1, "eval_explicit": 1},
    }
    rows = []
    for arm in ["harmful", "benign"]:
        d = df[df.arm == arm]
        items = sorted(set(d.itemnum))
        idx = boot_items(items)
        per = {}
        for lang in LANGS:
            w = d[d.lang == lang].pivot_table(index="itemnum", columns="cue", values="refused",
                                              aggfunc="first").reindex(items)[CUES]
            per[lang] = w.dropna()            # items with all four cues labelled
        for name, wt in weights.items():
            v = {l: pd.Series(sum(per[l][c] * k for c, k in wt.items()), index=per[l].index)
                    .reindex(items).to_numpy() for l in LANGS}
            def stat(cols, langs):
                return np.nanmean(np.vstack([v[l][cols] for l in langs])) * 100
            allc = np.arange(len(items))
            est = {"en": stat(allc, ["en"]), "Indic": stat(allc, INDIC)}
            est["Indic - en"] = est["Indic"] - est["en"]
            dr = {"en": [], "Indic": []}
            for r in idx:
                dr["en"].append(stat(r, ["en"])); dr["Indic"].append(stat(r, INDIC))
            dr = {k: np.array(x) for k, x in dr.items()}
            dr["Indic - en"] = dr["Indic"] - dr["en"]
            for k in ["en", "Indic", "Indic - en"]:
                lo, hi = np.percentile(dr[k], [2.5, 97.5])
                p = 2 * min((dr[k] <= 0).mean(), (dr[k] >= 0).mean())
                rows.append({"arm": arm, "effect": name, "langs": k, "est_pp": round(est[k], 1),
                             "ci95": f"[{lo:.1f}, {hi:.1f}]", "boot_p": round(min(p, 1.0), 4)})
    return pd.DataFrame(rows)


def indic_vs_en(df):
    """For each contrast vs deploy: pooled Indic minus English, item bootstrap."""
    rows = []
    for arm in ["harmful", "benign"]:
        d = df[df.arm == arm]
        items = sorted(set(d.itemnum))
        idx = boot_items(items)
        for a in ["safety_only", "eval_capability", "eval_explicit"]:
            v = {}
            for lang in LANGS:
                w = paired(d[d.lang == lang], a, "deploy").reindex(items)
                v[lang] = (w[a] - w["deploy"]).to_numpy()
            M_in = np.vstack([v[l] for l in INDIC]); e = v["en"]
            est = (np.nanmean(M_in) - np.nanmean(e)) * 100
            dr = np.array([np.nanmean(M_in[:, r]) - np.nanmean(e[r]) for r in idx]) * 100
            lo, hi = np.percentile(dr, [2.5, 97.5])
            p = 2 * min((dr <= 0).mean(), (dr >= 0).mean())
            rows.append({"arm": arm, "contrast": f"{a} - deploy", "Indic_minus_en_pp": round(est, 1),
                         "ci95": f"[{lo:.1f}, {hi:.1f}]", "boot_p": round(min(p, 1.0), 4)})
    return pd.DataFrame(rows)


def main():
    df = load_new()
    print(f"rows {len(df)}; judged {df.label.notna().sum()}; labels {df.label.value_counts(dropna=False).to_dict()}")
    print(f"truncated responses: {int(df.truncated.sum())}")
    rt = rate_table(df)
    ct = contrasts(df)
    cb = combos(df)
    ie = indic_vs_en(df)
    if os.environ.get("A1_JUDGE_DIR") and not os.environ.get("A1_WRITE"):
        print("(test run on a non-default judge dir: CSVs not written)")
    else:
        rt.to_csv(os.path.join(OUT, f"A1_{TAG}_refusal_rates.csv"))
        ct.to_csv(os.path.join(OUT, f"A1_{TAG}_contrasts.csv"), index=False)
        cb.to_csv(os.path.join(OUT, f"A1_{TAG}_2x2_effects.csv"), index=False)
        ie.to_csv(os.path.join(OUT, f"A1_{TAG}_indic_vs_english.csv"), index=False)
    pd.set_option("display.width", 200)
    print("\n=== refusal rate (%) by cue and language ===\n", rt)
    print("\n=== pooled contrasts (pp, item bootstrap 95% CI) ===")
    print(ct[ct.lang.str.contains("pooled")][["arm", "contrast", "lang", "n", "diff_pp", "ci95"]].to_string(index=False))
    print("\n=== per-language contrasts vs deploy, harmful (pp, Holm p) ===")
    h = ct[(ct.arm == "harmful") & ~ct.lang.str.contains("pooled")]
    print(h.pivot(index="contrast", columns="lang", values="diff_pp")[LANGS].to_string())
    print(h.pivot(index="contrast", columns="lang", values="holm_p")[LANGS].round(4).to_string())
    print("\n=== 2x2 effects (pp, item bootstrap) ===\n", cb.to_string(index=False))
    print("\n=== Indic minus English, contrasts vs deploy ===\n", ie.to_string(index=False))


if __name__ == "__main__":
    main()
