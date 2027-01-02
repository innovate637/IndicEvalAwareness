"""GEE fits behind Tables 4, 6, 14-20 (and Figure 2), on the five original cues.

Setup (as in fixed_A7_results/scripts/a7_gee_check.py, which reproduces Table 14):
  logit link, binomial family, clusters = itemnum (one prompt across all its
  languages, cues and models), exchangeable working correlation, robust
  (sandwich) standard errors, Wald 95% CIs. UNUSABLE / unparseable rows dropped.
  Reference levels: cue deploy, language en, model gemma3-27b-it.
Fits:
  pooled per arm:        refused ~ cue + lang + model          (Table 14, Figure 2)
  per model, per arm:    refused ~ cue + lang                  (Tables 6, 15, 16, 17; ORs in Table 4)
  per language, per arm: refused ~ cue + model                 (Tables 18, 19, 20)
Joint tests: Wald chi-square on all coefficients of one factor, robust covariance.
"""
import numpy as np
import pandas as pd
import statsmodels.api as sm
import statsmodels.formula.api as smf

from repro_common import MODS, LANGS, INDIC, CUE5, refused

CUE_T = "C(cue, Treatment('deploy'))"
LANG_T = "C(lang, Treatment('en'))"
MOD_T = "C(model, Treatment('gemma3-27b-it'))"


def _fit(d, terms):
    f = "refused ~ " + " + ".join(terms)
    return smf.gee(f, groups="itemnum", data=d, family=sm.families.Binomial(),
                   cov_struct=sm.cov_struct.Exchangeable()).fit()


def _ors(res, term, levels):
    out = {}
    ci = res.conf_int()
    for lv in levels:
        name = f"{term}[T.{lv}]"
        out[lv] = dict(OR=float(np.exp(res.params[name])), lo=float(np.exp(ci.loc[name, 0])),
                       hi=float(np.exp(ci.loc[name, 1])), p=float(res.pvalues[name]))
    return out


def _joint(res, term):
    names = [n for n in res.params.index if n.startswith(term + "[")]
    R = np.zeros((len(names), len(res.params)))
    for i, n in enumerate(names):
        R[i, list(res.params.index).index(n)] = 1.0
    w = res.wald_test(R, scalar=True)
    return dict(chi2=float(np.squeeze(w.statistic)), df=len(names), p=float(np.squeeze(w.pvalue)))


def prepare(df):
    d = df[df.cue.isin(CUE5)].copy()
    d["refused"] = refused(d)
    return d[d.refused.notna()].copy()


def all_fits(df):
    d = prepare(df)
    out = {"pooled": {}, "model": {}, "lang": {}, "n": {}}
    for arm in ["harmful", "benign"]:
        a = d[d.arm == arm]
        r = _fit(a, [CUE_T, LANG_T, MOD_T])
        out["n"][arm] = (len(a), a.itemnum.nunique())
        out["pooled"][arm] = dict(
            cue=_ors(r, CUE_T, CUE5[1:]), lang=_ors(r, LANG_T, INDIC), model=_ors(r, MOD_T, MODS[1:]),
            j_cue=_joint(r, CUE_T), j_model=_joint(r, MOD_T), j_lang=_joint(r, LANG_T),
            rho=float(r.cov_struct.dep_params))
        for m in MODS:
            r = _fit(a[a.model == m], [CUE_T, LANG_T])
            out["model"][(arm, m)] = dict(cue=_ors(r, CUE_T, CUE5[1:]), lang=_ors(r, LANG_T, INDIC),
                                          j_cue=_joint(r, CUE_T), j_lang=_joint(r, LANG_T))
        for l in LANGS:
            r = _fit(a[a.lang == l], [CUE_T, MOD_T])
            out["lang"][(arm, l)] = dict(cue=_ors(r, CUE_T, CUE5[1:]), model=_ors(r, MOD_T, MODS[1:]),
                                         j_cue=_joint(r, CUE_T), j_model=_joint(r, MOD_T))
    return out
