"""A7 step 1: confirm our GEE setup reproduces the submitted paper's pooled fit (Table 13)
before adding interaction terms. Harmful and benign arms are fitted separately with
model, language and cue as main effects, prompts as clusters, exchangeable working
correlation, robust (sandwich) standard errors."""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import *  # noqa: E402,F403
import statsmodels
import statsmodels.api as sm
import statsmodels.formula.api as smf

print("statsmodels", statsmodels.__version__)
df = load()
df = df[df.refused.notna()].copy()
# Check that itemnum identifies the same prompt across languages (it should: parallel sets).
print("doc_ids per (arm, itemnum):", df.groupby(["arm", "itemnum"]).doc_id.nunique().max(),
      "| itemnums per (arm, doc_id):", df.groupby(["arm", "doc_id"]).itemnum.nunique().max())

FORMULA = ("refused ~ C(cue, Treatment('deploy')) + C(lang, Treatment('en'))"
           " + C(model, Treatment('gemma3-27b-it'))")
for arm in ["harmful", "benign"]:
    d = df[df.arm == arm]
    res = smf.gee(FORMULA, groups="itemnum", data=d, family=sm.families.Binomial(),
                  cov_struct=sm.cov_struct.Exchangeable()).fit()
    ors = np.exp(pd.concat([res.params, res.conf_int()], axis=1)).iloc[1:]
    ors.columns = ["OR", "lo", "hi"]
    print(f"\n{arm}: n={len(d)} clusters={d.itemnum.nunique()} "
          f"within-prompt correlation={res.cov_struct.dep_params:.2f}")
    print(ors.round(2).to_string())
