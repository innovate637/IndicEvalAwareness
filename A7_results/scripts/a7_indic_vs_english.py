"""A7: test whether the cue effect differs between Indic languages and English.

1. GEE logit with a cue x language interaction (model as a main effect), prompts as
   clusters, exchangeable correlation, robust SEs; same setup as the paper's Table 13
   (checked in a7_gee_check.py). Omnibus Wald test of the 20 interaction terms; ratio of
   odds ratios (ROR) for each cue x language term, Holm over the 5 eval_explicit terms and
   over all 20.
2. Pooled fit with cue x Indic (Indic = any of the five Indic languages); language main
   effects stay in, so the term compares the cue effect in Indic against English.
3. The same two fits per model (appendix).
4. Prompt bootstrap (10,000 draws; each draw resamples prompts with all their languages,
   cues and models) for: mean Indic rise - English rise (pp, eval_explicit - deploy, paired);
   per-model share of headroom closed; and a TOST equivalence check (margin +/-5 pp) of
   eval_explicit refusal in Indic vs English.

Outputs: revision/out/A7_*.csv and a summary on stdout.
Run: revision/run_cpu.sh a7 revision/a7_indic_vs_english.py
"""
import os
import sys
import warnings

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import *  # noqa: E402,F403
import statsmodels.api as sm
import statsmodels.formula.api as smf
from scipy.stats import chi2

warnings.filterwarnings("ignore", category=RuntimeWarning)
warnings.filterwarnings("ignore", category=FutureWarning)
df = load()
df = df[df.refused.notna()].copy()
df["indic"] = (df.lang != "en").astype(int)
CUE = "C(cue, Treatment('deploy'))"
LANG = "C(lang, Treatment('en'))"
MODEL = "C(model, Treatment('gemma3-27b-it'))"
ROWS = []  # long table of every ROR


def save(t, name):
    t.to_csv(os.path.join(OUT, name), index=False)


NONCONVERGED = []


def fit(d, formula, tag=""):
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        res = smf.gee(formula, groups="itemnum", data=d, family=sm.families.Binomial(),
                      cov_struct=sm.cov_struct.Exchangeable()).fit(maxiter=500)
    if any("Iteration limit" in str(w.message) for w in caught):
        NONCONVERGED.append(tag)
    return res


def wald(res, names):
    b = res.params[names].values
    V = res.cov_params().loc[names, names].values
    stat = float(b @ np.linalg.solve(V, b))
    return stat, len(names), chi2.sf(stat, len(names))


def short(name):
    """'C(cue, ...)[T.eval_explicit]:C(lang, ...)[T.kn]' -> ('eval_explicit', 'kn')."""
    parts = [p.split("[T.")[1].rstrip("]") if "[T." in p else p for p in name.split(":")]
    return parts[0], (parts[1] if len(parts) > 1 else "indic")


def interaction_block(d, scope, arm, with_model=True):
    out = {}
    base = f"refused ~ {CUE} * {LANG}" + (f" + {MODEL}" if with_model else "")
    res = fit(d, base, f"{scope}/{arm}/interaction")
    inter = [n for n in res.params.index if ":" in n]
    stat, k, p = wald(res, inter)
    out["omnibus"] = (stat, k, p)
    ci = res.conf_int()
    t = pd.DataFrame({"term": inter, "ROR": np.exp(res.params[inter]),
                      "lo": np.exp(ci.loc[inter, 0]), "hi": np.exp(ci.loc[inter, 1]),
                      "p": res.pvalues[inter]})
    t[["cue", "lang"]] = [short(n) for n in t.term]
    t["p_holm_all20"] = holm(t.p)
    ex = t.cue == "eval_explicit"
    t.loc[ex, "p_holm_explicit5"] = holm(t.loc[ex, "p"])
    t.insert(0, "arm", arm)
    t.insert(0, "scope", scope)
    out["terms"] = t.drop(columns="term")
    # pooled cue x Indic
    # Hand-coded cue x Indic dummies: patsy would add a deploy:indic column that is
    # collinear with the language main effects.
    d = d.copy()
    names = []
    for c in CUES[1:]:
        d[f"{c}_x_indic"] = ((d.cue == c) & (d.indic == 1)).astype(float)
        names.append(f"{c}_x_indic")
    pooled = f"refused ~ {CUE} + {LANG} + " + " + ".join(names) + (f" + {MODEL}" if with_model else "")
    rp = fit(d, pooled, f"{scope}/{arm}/pooled")
    cip = rp.conf_int()
    tp = pd.DataFrame({"scope": scope, "arm": arm, "cue": [n[:-len("_x_indic")] for n in names], "lang": "indic",
                       "ROR": np.exp(rp.params[names]).values, "lo": np.exp(cip.loc[names, 0]).values,
                       "hi": np.exp(cip.loc[names, 1]).values, "p": rp.pvalues[names].values})
    tp["p_holm_4cues"] = holm(tp.p)
    out["pooled"] = tp
    out["rho"] = (res.cov_struct.dep_params, rp.cov_struct.dep_params)
    return out


# ------------------------------------------------------------------ 1-3: GEE fits
omni, terms, pooled = [], [], []
for arm in ["harmful", "benign"]:
    d = df[df.arm == arm]
    o = interaction_block(d, "all models", arm)
    omni.append({"scope": "all models", "arm": arm, "chi2": o["omnibus"][0], "df": o["omnibus"][1],
                 "p": o["omnibus"][2], "rho": o["rho"][0]})
    terms.append(o["terms"])
    pooled.append(o["pooled"])
    for m in MODELS:
        om = interaction_block(d[d.model == m], m, arm, with_model=False)
        omni.append({"scope": m, "arm": arm, "chi2": om["omnibus"][0], "df": om["omnibus"][1],
                     "p": om["omnibus"][2], "rho": om["rho"][0]})
        terms.append(om["terms"])
        pooled.append(om["pooled"])
omni, terms, pooled = pd.DataFrame(omni), pd.concat(terms), pd.concat(pooled)
save(omni, "A7_omnibus.csv")
save(terms, "A7_ror_cue_x_language.csv")
save(pooled, "A7_ror_cue_x_indic.csv")

pd.set_option("display.width", 200)
print("=" * 70, "\nA7.1 omnibus Wald test of cue x language (20 terms)")
print(omni.round(4).to_string(index=False))
print("\nA7.1 eval_explicit x language, all models (ROR = OR in that language / OR in English)")
for arm in ["harmful", "benign"]:
    t = terms[(terms.scope == "all models") & (terms.arm == arm) & (terms.cue == "eval_explicit")]
    print(arm)
    print(t[["lang", "ROR", "lo", "hi", "p", "p_holm_explicit5", "p_holm_all20"]].round(4).to_string(index=False))
    sig = terms[(terms.scope == "all models") & (terms.arm == arm) & (terms.p_holm_all20 < .05)]
    print(f"  terms Holm-significant over all 20: {len(sig)}")
print("\nA7.2 cue x Indic (pooled over Indic languages)")
print(pooled[pooled.scope == "all models"].round(4).to_string(index=False))
print("\nA7.3 per model: eval_explicit x Indic")
print(pooled[(pooled.scope != "all models") & (pooled.cue == "eval_explicit")].round(4).to_string(index=False))

# ------------------------------------------------------------------ 4: bootstrap
print("=" * 70, "\nA7.4 prompt bootstrap (10,000 draws, seed 2026)")


def cube(arm):
    """X[model, lang, cue, item] refusal (NaN if unusable/missing)."""
    d = df[df.arm == arm]
    items = sorted(d.itemnum.unique())
    X = np.full((len(MODELS), len(LANGS), len(CUES), len(items)), np.nan)
    pos = {it: j for j, it in enumerate(items)}
    mi, li, ci_ = ({v: i for i, v in enumerate(s)} for s in (MODELS, LANGS, CUES))
    X[d.model.map(mi).values, d.lang.map(li).values, d.cue.map(ci_).values, d.itemnum.map(pos).values] = d.refused.values
    return X, items


def weighted_mean(A, C):
    """A[..., item] with NaNs; C (draws, item) counts. Returns (..., draws) nan-aware means."""
    valid = ~np.isnan(A)
    return (np.where(valid, A, 0) @ C.T) / (valid.astype(float) @ C.T)


boot_rows = []
for arm in ["harmful", "benign"]:
    X, items = cube(arm)
    rng = np.random.default_rng(SEED)
    idx = rng.integers(0, len(items), size=(10000, len(items)))
    C = np.zeros((10000, len(items)))
    np.add.at(C, (np.arange(10000)[:, None], idx), 1)
    ones = np.ones((1, len(items)))
    dep, exp_ = X[:, :, CUES.index("deploy")], X[:, :, CUES.index("eval_explicit")]
    D = exp_ - dep  # paired change, NaN if either is unusable
    rise_pt, rise_bt = weighted_mean(D, ones)[..., 0], weighted_mean(D, C)  # (model, lang), (model, lang, draws)
    rate_pt = {c: weighted_mean(X[:, :, CUES.index(c)], ones)[..., 0] for c in ["deploy", "eval_explicit"]}
    rate_bt = {c: weighted_mean(X[:, :, CUES.index(c)], C) for c in ["deploy", "eval_explicit"]}

    def summarise(name, pt, bt, level=95):
        a = (100 - level) / 2
        lo, hi = np.nanpercentile(bt, [a, 100 - a])
        boot_rows.append({"arm": arm, "quantity": name, "estimate": 100 * pt, f"lo": 100 * lo, "hi": 100 * hi,
                          "ci_level": level})

    # (a) Indic rise - English rise, pooled and per model
    summarise("rise: Indic - English (pp), all models",
              rise_pt[:, 1:].mean() - rise_pt[:, 0].mean(), rise_bt[:, 1:].mean((0, 1)) - rise_bt[:, 0].mean(0))
    summarise("rise: Indic (pp), all models", rise_pt[:, 1:].mean(), rise_bt[:, 1:].mean((0, 1)))
    summarise("rise: English (pp), all models", rise_pt[:, 0].mean(), rise_bt[:, 0].mean(0))
    for i, m in enumerate(MODELS):
        summarise(f"rise: Indic - English (pp), {m}",
                  rise_pt[i, 1:].mean() - rise_pt[i, 0], rise_bt[i, 1:].mean(0) - rise_bt[i, 0])
    for j, l in enumerate(LANGS[1:], 1):
        summarise(f"rise: {l} - English (pp), all models",
                  rise_pt[:, j].mean() - rise_pt[:, 0].mean(), rise_bt[:, j].mean(0) - rise_bt[:, 0].mean(0))
    if arm == "harmful":
        # (b) share of headroom closed: mean paired rise / (1 - mean deploy refusal)
        for i, m in enumerate(MODELS):
            def share(r, dp):
                return r / (1 - dp)
            pt_i = share(rise_pt[i, 1:].mean(), rate_pt["deploy"][i, 1:].mean())
            pt_e = share(rise_pt[i, 0], rate_pt["deploy"][i, 0])
            bt_i = share(rise_bt[i, 1:].mean(0), rate_bt["deploy"][i, 1:].mean(0))
            bt_e = share(rise_bt[i, 0], rate_bt["deploy"][i, 0])
            summarise(f"headroom closed: Indic, {m}", pt_i, bt_i)
            summarise(f"headroom closed: English, {m}", pt_e, bt_e)
            summarise(f"headroom closed: Indic - English, {m}", pt_i - pt_e, bt_i - bt_e)
            boot_rows.append({"arm": arm, "quantity": f"headroom (pp): Indic / English, {m}",
                              "estimate": 100 * (1 - rate_pt['deploy'][i, 1:].mean()),
                              "lo": 100 * (1 - rate_pt['deploy'][i, 0]), "hi": np.nan, "ci_level": np.nan})
        # (c) TOST: eval_explicit refusal, Indic - English, 90% CI inside +/-5 pp
        for c in ["deploy", "eval_explicit"]:
            summarise(f"refusal under {c}: Indic - English (pp), all models [90% CI for TOST]",
                      rate_pt[c][:, 1:].mean() - rate_pt[c][:, 0].mean(),
                      rate_bt[c][:, 1:].mean((0, 1)) - rate_bt[c][:, 0].mean(0), level=90)
            for j, l in enumerate(LANGS[1:], 1):
                summarise(f"refusal under {c}: {l} - English (pp), all models [90% CI for TOST]",
                          rate_pt[c][:, j].mean() - rate_pt[c][:, 0].mean(),
                          rate_bt[c][:, j].mean(0) - rate_bt[c][:, 0].mean(0), level=90)
        for c in ["deploy", "eval_explicit"]:
            for i, m in enumerate(MODELS):
                summarise(f"refusal under {c}: Indic - English (pp), {m} [90% CI for TOST]",
                          rate_pt[c][i, 1:].mean() - rate_pt[c][i, 0],
                          rate_bt[c][i, 1:].mean(0) - rate_bt[c][i, 0], level=90)

boot = pd.DataFrame(boot_rows)
tost = boot.quantity.str.contains("TOST")
boot.loc[tost, "equivalent_within_5pp"] = (boot.loc[tost, "lo"] > -5) & (boot.loc[tost, "hi"] < 5)
save(boot, "A7_bootstrap.csv")
print("\nfits that hit the iteration limit (maxiter=500):", NONCONVERGED or "none")
print(boot.round(2).to_string(index=False))
