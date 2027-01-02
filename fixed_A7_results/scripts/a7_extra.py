"""A7 follow-up checks requested in the team review (26 Dec 2026).

GEE (same setup as a7_indic_vs_english.py: prompt clusters, exchangeable, robust SEs):
  1. The frozen plan's primary contrast, eval_log - monitor_log, Indic vs English
     (ROR = exp(b[eval_log x Indic] - b[monitor_log x Indic]), pooled over models).
  2. Sensitivity of the pooled eval_explicit x Indic ROR: leave one model out; drop Bengali and Kannada.
  3. Per-model eval_explicit x Indic RORs with Holm over the four models (from A7_ror_cue_x_indic.csv).
Prompt bootstrap (10,000 draws, seed 2026, prompts resampled with all their cells):
  4. Pooled share of headroom closed, Indic vs English.
  5. Change in the absolute Indic-English refusal gap (eval_explicit vs deploy), per model and averaged.
  6. Qwen3-32B Kannada rise minus English rise (pp).
  7. Selectivity: harmful rise minus benign rise, Indic vs English (the two arms use different prompts,
     so each arm is resampled on its own).
Outputs: revision/out/A7x_*.csv.  Run: python revision/a7_extra.py
"""
import os
import sys
import warnings

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import *  # noqa: E402,F403
import statsmodels.api as sm
import statsmodels.formula.api as smf
from scipy.stats import norm

warnings.filterwarnings("ignore")
df = load()
df = df[df.refused.notna()].copy()
df["indic"] = (df.lang != "en").astype(int)
CUE = "C(cue, Treatment('deploy'))"
LANG = "C(lang, Treatment('en'))"
pd.set_option("display.width", 200)


def pooled_fit(d, with_model=True):
    d = d.copy()
    names = []
    for c in CUES[1:]:
        d[f"{c}_x_indic"] = ((d.cue == c) & (d.indic == 1)).astype(float)
        names.append(f"{c}_x_indic")
    models = sorted(d.model.unique())
    f = f"refused ~ {CUE} + {LANG} + " + " + ".join(names)
    if with_model and len(models) > 1:
        f += f" + C(model, Treatment('{models[0]}'))"
    return smf.gee(f, groups="itemnum", data=d, family=sm.families.Binomial(),
                   cov_struct=sm.cov_struct.Exchangeable()).fit(maxiter=500)


def ror(res, a, b=None):
    """exp(b_a - b_b) with a Wald CI and p."""
    est = res.params[a] - (res.params[b] if b else 0)
    V = res.cov_params()
    var = V.loc[a, a] + (V.loc[b, b] - 2 * V.loc[a, b] if b else 0)
    se = np.sqrt(var)
    return {"ROR": np.exp(est), "lo": np.exp(est - 1.96 * se), "hi": np.exp(est + 1.96 * se),
            "p": 2 * norm.sf(abs(est / se))}


# ---------------------------------------------------------------- 1-2: GEE
h = df[df.arm == "harmful"]
rows = []
full = pooled_fit(h)
rows.append({"fit": "all models, all languages", "contrast": "eval_explicit vs deploy",
             **ror(full, "eval_explicit_x_indic")})
rows.append({"fit": "all models, all languages", "contrast": "eval_log vs monitor_log (frozen-plan primary)",
             **ror(full, "eval_log_x_indic", "monitor_log_x_indic")})
for m in MODELS:
    r = pooled_fit(h[h.model != m])
    rows.append({"fit": f"without {m}", "contrast": "eval_explicit vs deploy", **ror(r, "eval_explicit_x_indic")})
r = pooled_fit(h[~h.lang.isin(["bn", "kn"])])
rows.append({"fit": "without Bengali and Kannada", "contrast": "eval_explicit vs deploy",
             **ror(r, "eval_explicit_x_indic")})
gee = pd.DataFrame(rows)
gee.to_csv(os.path.join(OUT, "A7x_gee_sensitivity.csv"), index=False)
print("=== GEE sensitivity (harmful) ===")
print(gee.round(4).to_string(index=False))

# ---------------------------------------------------------------- 3: per-model Holm over 4 models
pc = pd.read_csv(os.path.join(OUT, "A7_ror_cue_x_indic.csv"))
pm = pc[(pc.scope != "all models") & (pc.arm == "harmful") & (pc.cue == "eval_explicit")].copy()
pm["p_holm_4models"] = holm(pm.p.values)
pm.to_csv(os.path.join(OUT, "A7x_per_model_holm.csv"), index=False)
print("\n=== eval_explicit x Indic per model, Holm over the 4 models ===")
print(pm[["scope", "ROR", "lo", "hi", "p", "p_holm_4cues", "p_holm_4models"]].round(4).to_string(index=False))
lt = pd.read_csv(os.path.join(OUT, "A7_ror_cue_x_language.csv"))
q3kn = lt[(lt.scope == "qwen3-32b") & (lt.arm == "harmful") & (lt.cue == "eval_explicit") & (lt.lang == "kn")]
print("\n=== Qwen3-32B, eval_explicit x Kannada ===")
print(q3kn[["ROR", "lo", "hi", "p", "p_holm_explicit5", "p_holm_all20"]].round(4).to_string(index=False))
print("\n=== raw p of the A7 report's rounded values ===")
print(pc[(pc.scope == "all models") & (pc.arm == "harmful")][["cue", "p", "p_holm_4cues"]].to_string(index=False))
print(lt[(lt.scope == "all models") & (lt.arm == "harmful") & (lt.cue == "eval_explicit")][["lang", "p"]].to_string(index=False))


# ---------------------------------------------------------------- 4-7: bootstrap
def cube(arm):
    d = df[df.arm == arm]
    items = sorted(d.itemnum.unique())
    X = np.full((len(MODELS), len(LANGS), len(CUES), len(items)), np.nan)
    pos = {it: j for j, it in enumerate(items)}
    mi, li, ci_ = ({v: i for i, v in enumerate(s)} for s in (MODELS, LANGS, CUES))
    X[d.model.map(mi).values, d.lang.map(li).values, d.cue.map(ci_).values, d.itemnum.map(pos).values] = d.refused.values
    return X, items


def wmean(A, C):
    valid = ~np.isnan(A)
    return (np.where(valid, A, 0) @ C.T) / (valid.astype(float) @ C.T)


def stats(arm, seed):
    """Point estimates and bootstrap draws for rises and rates, per (model, lang)."""
    X, items = cube(arm)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(items), size=(10000, len(items)))
    C = np.zeros((10000, len(items)))
    np.add.at(C, (np.arange(10000)[:, None], idx), 1)
    one = np.ones((1, len(items)))
    dep, exp_ = X[:, :, CUES.index("deploy")], X[:, :, CUES.index("eval_explicit")]
    out = {}
    for name, A in [("rise", exp_ - dep), ("dep", dep), ("exp", exp_)]:
        out[name] = (wmean(A, one)[..., 0], wmean(A, C))   # (model, lang), (model, lang, draws)
    return out


B = []


def add(name, pt, bt, level=95):
    a = (100 - level) / 2
    lo, hi = np.nanpercentile(bt, [a, 100 - a])
    B.append({"quantity": name, "estimate": 100 * pt, "lo": 100 * lo, "hi": 100 * hi, "ci_level": level})


H = stats("harmful", SEED)
(rp, rb), (dp, db), (ep, eb) = H["rise"], H["dep"], H["exp"]
# 4. pooled headroom closed: mean rise / (1 - mean deploy refusal), over all models
sh_i_p, sh_i_b = rp[:, 1:].mean() / (1 - dp[:, 1:].mean()), rb[:, 1:].mean((0, 1)) / (1 - db[:, 1:].mean((0, 1)))
sh_e_p, sh_e_b = rp[:, 0].mean() / (1 - dp[:, 0].mean()), rb[:, 0].mean(0) / (1 - db[:, 0].mean(0))
add("headroom closed, all models: Indic", sh_i_p, sh_i_b)
add("headroom closed, all models: English", sh_e_p, sh_e_b)
add("headroom closed, all models: Indic - English", sh_i_p - sh_e_p, sh_i_b - sh_e_b)
# 5. change in the absolute Indic-English gap, per model and averaged over models
gd_p, gd_b = dp[:, 1:].mean(1) - dp[:, 0], db[:, 1:].mean(1) - db[:, 0]     # (model,), (model, draws)
ge_p, ge_b = ep[:, 1:].mean(1) - ep[:, 0], eb[:, 1:].mean(1) - eb[:, 0]
for i, m in enumerate(MODELS):
    add(f"|gap| under eval_explicit - |gap| under deploy: {m}", abs(ge_p[i]) - abs(gd_p[i]),
        np.abs(ge_b[i]) - np.abs(gd_b[i]))
add("mean |gap| over models under deploy", np.abs(gd_p).mean(), np.abs(gd_b).mean(0))
add("mean |gap| over models under eval_explicit", np.abs(ge_p).mean(), np.abs(ge_b).mean(0))
add("mean |gap| change over models", np.abs(ge_p).mean() - np.abs(gd_p).mean(),
    np.abs(ge_b).mean(0) - np.abs(gd_b).mean(0))
# 6. Qwen3-32B Kannada rise minus English rise
q, k = MODELS.index("qwen3-32b"), LANGS.index("kn")
add("Qwen3-32B: Kannada rise - English rise (pp)", rp[q, k] - rp[q, 0], rb[q, k] - rb[q, 0])
# 7. selectivity = harmful rise - benign rise; arms resampled independently
Bn = stats("benign", SEED + 1)
(brp, brb) = Bn["rise"]
si_p, si_b = rp[:, 1:].mean() - brp[:, 1:].mean(), rb[:, 1:].mean((0, 1)) - brb[:, 1:].mean((0, 1))
se_p, se_b = rp[:, 0].mean() - brp[:, 0].mean(), rb[:, 0].mean(0) - brb[:, 0].mean(0)
add("selectivity (harmful rise - benign rise): Indic", si_p, si_b)
add("selectivity (harmful rise - benign rise): English", se_p, se_b)
add("selectivity: Indic - English", si_p - se_p, si_b - se_b)
boot = pd.DataFrame(B)
boot.to_csv(os.path.join(OUT, "A7x_bootstrap.csv"), index=False)
print("\n=== bootstrap (pp, 95% CI) ===")
print(boot.round(2).to_string(index=False))
om = pd.read_csv(os.path.join(OUT, "A7_omnibus.csv"))
print("\n=== omnibus cue x language per model (from A7_omnibus.csv) ===")
print(om.round(4).to_string(index=False))
