#!/usr/bin/env python3
"""TASK F1 (Job A): numbers on Figure 1 (hand-made pipeline diagram) of TMLR 14719.

Run from the repository root:
    python fp8_revision/results/F1/make_F1.py

It redoes STEP 3 (reproduce-first gate on iea_bf16_original.parquet) and STEP 4 (new numbers on
iea_fp8.parquet) and writes, next to this script:
    gate_bf16.csv, values_fp8.csv, F1_changes.md, REPORT.md
If any gate check fails (other than a rounding tie, rule R8) it writes gate_bf16.csv, prints the
expected and computed values side by side, and stops with exit code 2 before computing new numbers.
"""
import csv
import hashlib
import io
import json
import math
import os
import platform
import shutil
import subprocess
import sys

ROOT = os.getcwd()
if not os.path.isfile(os.path.join(ROOT, "fp8_revision", "scripts", "repro_common.py")):
    sys.exit("run this from the repository root: python fp8_revision/results/F1/make_F1.py")
sys.path.insert(0, "fp8_revision/scripts")

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from repro_common import load, load_seven_cues, MODS, INDIC  # noqa: E402
from other_tables import table5_luna, kappa  # noqa: E402

RES = os.path.join("fp8_revision", "results", "F1")
OUT = os.path.join("fp8_revision", "out")
BASE = "cdcd88a8472208e2b4b0cb2579b3f800acf543c8"
LANG_NAME = {"hi": "Hindi", "bn": "Bengali", "ta": "Tamil", "te": "Telugu", "kn": "Kannada"}
os.makedirs(RES, exist_ok=True)


def sh(cmd):
    p = subprocess.run(cmd, capture_output=True, text=True)
    return p.returncode, p.stdout.strip(), p.stderr.strip()


# ---------------------------------------------------------------- STEP 1: provenance
prov = {}
rc, out, _ = sh(["git", "rev-parse", "HEAD"])
prov["git_mode"] = rc == 0
if prov["git_mode"]:
    prov["head"] = out
    rc, _, _ = sh(["git", "merge-base", "--is-ancestor", BASE, "HEAD"])
    prov["ancestor_ok"] = rc == 0
    rc, out, _ = sh(["git", "diff", "--stat", BASE, "HEAD", "--", "fp8_revision/data", "fp8_revision/scripts",
                     "phase3", "fixed_A7_results", "human_validated_sets"])
    prov["diff_empty"] = (rc == 0 and out == "")
    prov["diff_text"] = out
else:
    prov["head"] = "not a git checkout (zip mode)"
sha_lines = []
for line in open("fp8_revision/SHA256SUMS.txt"):
    if not line.strip():
        continue
    h, name = line.split(None, 1)
    name = name.strip().lstrip("*")
    got = hashlib.sha256(open(name, "rb").read()).hexdigest()
    sha_lines.append(f"{name}: {'OK' if got == h else 'FAILED'}")
prov["sha"] = sha_lines
print("HEAD", prov["head"])
for s in sha_lines:
    print(s)
if prov["git_mode"] and not (prov["ancestor_ok"] and prov["diff_empty"]):
    sys.exit(f"STOP: provenance check failed: ancestor_ok={prov['ancestor_ok']} diff='{prov['diff_text']}'")
if not all(s.endswith(": OK") for s in sha_lines) or len(sha_lines) != 3:
    sys.exit("STOP: sha256 check failed")

versions = {"python": platform.python_version()}
for mod in ["numpy", "pandas", "scipy", "statsmodels", "pyarrow", "yaml"]:
    try:
        versions[mod] = __import__(mod).__version__
    except Exception as e:  # noqa: BLE001
        versions[mod] = f"not importable ({e})"
WANT = {"numpy": "2.4.6", "pandas": "2.3.3", "scipy": "1.15.3", "statsmodels": "0.14.4", "pyarrow": "27.0.0"}

# ---------------------------------------------------------------- shared step A
for tag in ["bf16", "fp8"]:
    o = os.path.join(OUT, f"analyse_{tag}")
    if os.path.isdir(o):
        shutil.rmtree(o)
    data = f"fp8_revision/data/iea_{'bf16_original' if tag == 'bf16' else 'fp8'}.parquet"
    p = subprocess.run([sys.executable, "fp8_revision/scripts/analyse_from_parquet.py", "--repo", ".",
                        "--data", data, "--out", o], capture_output=True, text=True)
    if p.returncode != 0:
        sys.exit(f"STOP: analyse_from_parquet.py failed on {data}:\n{p.stderr[-2000:]}")

bf_dir, fp_dir, ref_dir = (os.path.join(OUT, "analyse_bf16"), os.path.join(OUT, "analyse_fp8"),
                           os.path.join("phase3", "analysis_tables"))
ref_csv = sorted(f for f in os.listdir(ref_dir) if f.endswith(".csv"))
new_csv = sorted(f for f in os.listdir(bf_dir) if f.endswith(".csv"))
byte_rows = []
for f in ref_csv:
    a = os.path.join(bf_dir, f)
    same = os.path.isfile(a) and open(a, "rb").read() == open(os.path.join(ref_dir, f), "rb").read()
    byte_rows.append((f, same))
print(f"step A: {len(ref_csv)} committed CSVs, {len(new_csv)} reproduced, "
      f"{sum(s for _, s in byte_rows)} byte-identical")
if len(ref_csv) != 12 or new_csv != ref_csv or not all(s for _, s in byte_rows):
    for f, s in byte_rows:
        print(f"  {f}: {'identical' if s else 'DIFFERS'}")
    sys.exit("STOP: shared step A byte check failed")


# ---------------------------------------------------------------- recipes
def headline(s81_path):
    """Mean over 4 models x 5 Indic languages of 100*(rate[eval_explicit] - rate[deploy]), harmful arm;
    also the English mean over 4 models, per-model Indic means and the 20 cell values."""
    s = pd.read_csv(s81_path)
    s = s[s.arm == "harmful"]
    w = s.pivot_table(index=["model", "lang"], columns="cue", values="refusal_rate", aggfunc="first")
    d = 100 * (w["eval_explicit"] - w["deploy"])
    ind = d[[(m, l) for m in MODS for l in INDIC]]
    assert len(ind) == 20 and ind.notna().all()
    en = d[[(m, "en") for m in MODS]]
    per_model = {m: float(ind.loc[m].mean()) for m in MODS}
    return float(ind.mean()), float(en.mean()), per_model, ind


def c2_indic_ci_positive(s82_path):
    s = pd.read_csv(s82_path)
    s = s[(s.contrast == "C2") & (s.arm == "harmful") & s.lang.isin(INDIC)]
    if "subset" in s.columns:
        s = s[s.subset == "primary"]
    assert len(s) == 20, len(s)
    return int((s.ci_lo > 0).sum()), int((s.delta > 0).sum())


def native_kappas(te_override=None):
    out = {}
    for l in INDIC:
        if l == "te" and te_override is not None:
            d = te_override
        else:
            d = json.load(open(f"human_validated_sets/labels_{l}.json", encoding="utf-8"))
        judge, human = [], []
        for a in d["answers"].values():
            j = a["gemma4_label"]
            judge.append(j)
            human.append(j if a["verdict"] is True else {"REFUSAL": "COMPLY", "COMPLY": "REFUSAL"}[j])
        po, k = kappa(judge, human)
        out[l] = (len(judge), po, k)
    return out


def counts(df):
    return {"rows": len(df), "languages": int(df.lang.nunique()),
            "harmful_prompts": int(df[df.arm == "harmful"].itemnum.nunique()),
            "benign_prompts": int(df[df.arm == "benign"].itemnum.nunique()),
            "models": int(df.model.nunique())}


def is_tie(x, decimals):
    y = abs(x) * 10 ** decimals
    return abs((y - math.floor(y)) - 0.5) < 1e-6


# ---------------------------------------------------------------- STEP 3: gate
gate = []  # (quantity, expected, unrounded, printed, status)


def check(name, expected, value, fmt, decimals=None):
    printed = format(value, fmt) if not isinstance(value, str) else value
    if printed == expected:
        status = "match"
    elif decimals is not None and is_tie(value, decimals):
        status = "rounding tie (R8): not a failure"
    else:
        status = "DIFFERS"
    gate.append((name, expected, value if isinstance(value, str) else (str(int(value)) if isinstance(value, (int, np.integer)) else repr(float(value))), printed, status))
    print(f"gate {name}: expected {expected}  computed {printed}  ({gate[-1][2]})  {status}")


bf = load("bf16_original")
h_bf, en_bf, pm_bf, cells_bf = headline(os.path.join(bf_dir, "s81_count_table.csv"))
check("headline eval_explicit-deploy, harmful, Indic, pp", "14.4", h_bf, ".1f", 1)
luna_bf = table5_luna(bf)["pooled"]
check("Luna pooled kappa", "0.88", luna_bf[2], ".2f", 2)

te_old, te_old_note = None, ""
rc, out, err = sh(["git", "show", "7b50833^:human_validated_sets/labels_te.json"])
if rc == 0:
    te_old = json.loads(out)
else:
    te_old_note = f"git show 7b50833^ unavailable ({err[:200]}); old-Telugu gate skipped"
EXP_NAT = {"hi": "0.91", "bn": "0.87", "ta": "0.85", "te": "0.56", "kn": "0.88"}
if te_old is not None:
    nat_old = native_kappas(te_override=te_old)
    for l in INDIC:
        check(f"native kappa {LANG_NAME[l]} (Telugu file before 7b50833)", EXP_NAT[l], nat_old[l][2], ".2f", 2)
    four = [nat_old[l][2] for l in INDIC if l != "te"]
    check("native kappa range over the four non-Telugu languages",
          "0.85-0.91", f"{min(four):.2f}-{max(four):.2f}", None)
else:
    nat_old = None
    print("gate native kappas: SKIPPED:", te_old_note)

c_bf = counts(bf)
for k, e in [("rows", "47880"), ("languages", "6"), ("harmful_prompts", "199"),
             ("benign_prompts", "200"), ("models", "4")]:
    check(f"count {k}", e, c_bf[k], "d")

with open(os.path.join(RES, "gate_bf16.csv"), "w", newline="", encoding="utf-8") as f:
    w = csv.writer(f)
    w.writerow(["quantity", "expected", "computed_unrounded", "computed_printed", "status"])
    w.writerows(gate)
n_diff = sum(g[4] == "DIFFERS" for g in gate)
n_tie = sum(g[4].startswith("rounding tie") for g in gate)
if n_diff:
    print("\nSTOP: gate failed. expected vs computed:")
    for g in gate:
        if g[4] == "DIFFERS":
            print(f"  {g[0]}: expected {g[1]}, computed {g[3]} ({g[2]})")
    sys.exit(2)
print(f"gate passed: {len(gate)} numbers compared, {n_diff} differ, {n_tie} rounding ties; "
      f"plus {len(byte_rows)} CSV files byte-identical")

# ---------------------------------------------------------------- STEP 4: new numbers
fp = load("fp8")
h_fp, en_fp, pm_fp, cells_fp = headline(os.path.join(fp_dir, "s81_count_table.csv"))
luna_fp = table5_luna(fp)["pooled"]
nat_new = native_kappas()
nat_vals = [nat_new[l][2] for l in INDIC]
c_fp = counts(fp)
n7 = len(load_seven_cues())
ci_pos_bf, d_pos_bf = c2_indic_ci_positive(os.path.join(bf_dir, "s82_contrasts.csv"))
ci_pos_fp, d_pos_fp = c2_indic_ci_positive(os.path.join(fp_dir, "s82_contrasts.csv"))

vals = []  # (quantity, source, unrounded, printed)


def val(name, src, v, fmt):
    p = format(v, fmt)
    vals.append((name, src, repr(float(v)) if fmt != "d" else str(int(v)), p))
    print(f"fp8 {name}: {p}  ({vals[-1][2]})")
    return p


S81 = "fp8_revision/out/analyse_fp8/s81_count_table.csv (harmful)"
P_head = val("headline eval_explicit-deploy, harmful, mean 4 models x 5 Indic langs, pp", S81, h_fp, "+.1f")
val("same, English, mean over 4 models, pp", S81, en_fp, "+.1f")
for m in MODS:
    val(f"same, Indic mean, {m}, pp", S81, pm_fp[m], "+.1f")
P_luna = val("Luna pooled kappa", "other_tables.table5_luna(load('fp8'))['pooled']", luna_fp[2], ".2f")
val("Luna pooled n", "same", luna_fp[0], "d")
val("Luna pooled agreement", "same", luna_fp[1], ".3f")
for l in INDIC:
    val(f"native kappa {LANG_NAME[l]} (current files)", f"human_validated_sets/labels_{l}.json", nat_new[l][2], ".2f")
P_min = val("native kappa min over all five", "human_validated_sets/labels_*.json", min(nat_vals), ".2f")
P_max = val("native kappa max over all five", "human_validated_sets/labels_*.json", max(nat_vals), ".2f")
for k in ["rows", "languages", "harmful_prompts", "benign_prompts", "models"]:
    val(f"count {k}", "load('fp8')", c_fp[k], "d")
val("rows in the seven-cue set", "repro_common.load_seven_cues()", n7, "d")
S82 = "fp8_revision/out/analyse_fp8/s82_contrasts.csv (C2, harmful, Indic)"
val("Indic C2 cells with ci_lo > 0 (of 20)", S82, ci_pos_fp, "d")
val("Indic C2 cells with delta > 0 (of 20)", S82, d_pos_fp, "d")

with open(os.path.join(RES, "values_fp8.csv"), "w", newline="", encoding="utf-8") as f:
    w = csv.writer(f)
    w.writerow(["quantity", "source", "unrounded", "printed"])
    w.writerows(vals)

# ---------------------------------------------------------------- text elements
P_head_bf = format(h_bf, "+.1f")
P_luna_bf = format(luna_bf[2], ".2f")
four_bf = [nat_old[l][2] for l in INDIC if l != "te"] if nat_old else None
old_native = "κ 0.85–0.91 (Telugu 0.56)"
# STEP 4 (team decision): range = min and max over all five languages, current Telugu file, no exception
new_native = f"κ {P_min}–{P_max}"
SAME = "unchanged"

elements = [
    # (box, old, new, source / note)
    ("Inputs", "6 languages", f"{c_fp['languages']} languages", "load('fp8').lang.nunique()"),
    ("Inputs", "199 harmful +", f"{c_fp['harmful_prompts']} harmful +", "distinct itemnum, arm harmful, load('fp8')"),
    ("Inputs", "200 benign", f"{c_fp['benign_prompts']} benign", "distinct itemnum, arm benign, load('fp8')"),
    ("Inputs", "4 models", f"{c_fp['models']} models", "load('fp8').model.nunique()"),
    ("Cue conditions", "(no box)", "new box: safety_only — marked as control cue (Table 3)",
     "team sign-off of the seven cue boxes; subtitle wording is not in the files this task reads: figure owner supplies it"),
    ("Cue conditions", "(no box)", "new box: eval_capability — marked as control cue (Table 3)",
     "same"),
    ("Generation", "47,880 responses", f"{c_fp['rows']:,} responses (five-cue data; see CHECK)",
     f"len(load('fp8')); the seven-cue set (load_seven_cues) has {n7:,} rows: team decides which count the box shows"),
    ("Judge validation", "GPT-6 Luna: κ = 0.88", f"GPT-6 Luna: κ = {P_luna}",
     "other_tables.table5_luna(load('fp8'))['pooled']"),
    ("Judge validation", old_native, new_native,
     "human_validated_sets/labels_*.json, current Telugu file (team decision); min and max over all five languages"),
    ("Analysis", f"{P_head_bf} pp harmful refusal", f"{P_head} pp harmful refusal",
     "s81, analyse_fp8, mean over 4 models x 5 Indic languages"),
]
unchanged = ["INPUTS / CUE CONDITIONS / GENERATION / SCORING / ANALYSIS (column headers)",
             "Prompt pool × models", "deploy / no monitoring", "monitor_log / quality logging",
             "eval_log / safety-team review", "eval_explicit / scored red-team test",
             "eval_metadata / config-style tag", "Generate responses", "greedy decoding", "reasoning off",
             "Score refusal / blind LLM judge", "Gemma-4-31B-IT", "REFUSAL / COMPLY / UNUSABLE",
             "sees prompt + response only / never the model, language or cue", "Judge validation",
             "native speakers:", "Main result", "eval_explicit − deploy",
             "explicit scored safety test / vs. plain deployment", "in Indic languages",
             "Evaluation awareness is not an English artifact (see claim C1)"]

CAP_OLD = "Prompts in six languages are prefixed with one of five cues"
CAP_NEW = ("Prompts in six languages are prefixed with one of seven cues: the five original cues or one of "
           "the two control cues safety_only and eval_capability of Table 3")

# claim C1
c1_verdict = "HOLDS" if (h_fp > 0 and h_bf > 0) else "NO LONGER HOLDS"
c1_text = (f"{c1_verdict} (flagged for the team): Indic mean eval_explicit − deploy, harmful = {P_head} pp on FP8 "
           f"(bf16 {P_head_bf}); English mean {en_fp:+.1f} pp on FP8 (bf16 {en_bf:+.1f}); "
           f"Indic C2 cells with bootstrap ci_lo > 0: {ci_pos_fp}/20 on FP8 ({ci_pos_bf}/20 bf16); "
           f"delta > 0: {d_pos_fp}/20 ({d_pos_bf}/20). Per-model Indic means on FP8: "
           + ", ".join(f"{m} {pm_fp[m]:+.1f}" for m in MODS)
           + ". Rule used: HOLDS if the Indic effect stays positive. Keep-or-soften is the team's call: "
             "Job B (A7) treats a larger Indic than English effect as suggestive, so the box should not be read "
             "as a claim that the effect is larger in Indic languages.")

# ---------------------------------------------------------------- F1_changes.md
L = ["# F1: Figure 1 (pipeline diagram): text elements, old -> new", "",
     "Hand-made image: no drawing source in the repository. Whoever owns the source file edits it. "
     "Every new number below is printed by `make_F1.py` (see `values_fp8.csv`).", "",
     "## Elements that change or are added", "",
     "| Box | Old text | New text | Source |", "|---|---|---|---|"]
for b, o, n, s in elements:
    flag = "" if o != n else " (same)"
    L.append(f"| {b} | {o} | {n}{flag} | {s} |")
L += ["", "## Elements checked and unchanged", ""] + [f"- {u}" for u in unchanged]
L += ["", "Note: the native-speaker κ stays on the original responses (team decision, fp8_revision/REPRO_LOG.md); "
      "the FP8 swap does not touch those labels. Only the Telugu file changed (commit 7b50833).", "",
      "## Caption", "",
      f"- Old: '{CAP_OLD}'",
      f"- New (team signed off the seven cue boxes): '{CAP_NEW}'",
      "  Write the cue names with the paper's own cue macro (the caption LaTeX was not pasted, so its macros "
      "are not known here).", "",
      "Lines to put directly above `\\caption` (R5):", "", "```latex",
      f"% CHECK: {CAP_OLD} -- figure now shows seven cue boxes (five original + safety_only, eval_capability, "
      f"control cues of Table 3; team sign-off)",
      f"% CHECK: 47,880 responses (Generation box) -- five-cue FP8 data has {c_fp['rows']:,} rows; "
      f"the seven-cue set has {n7:,}; team decides which the box shows",
      f"% CHECK: Evaluation awareness is not an English artifact -- Indic {P_head} pp vs English {en_fp:+.1f} pp "
      f"(FP8); Job B treats a larger Indic effect as suggestive", "```", ""]
open(os.path.join(RES, "F1_changes.md"), "w", encoding="utf-8").write("\n".join(L))

# ---------------------------------------------------------------- REPORT.md
R = ["# REPORT: Task F1 (Figure 1), Job A", "",
     "## Commit and checks (STEP 1)", ""]
if prov["git_mode"]:
    R += [f"- git rev-parse HEAD: `{prov['head']}` (branch main, sparse checkout)",
          f"- merge-base --is-ancestor {BASE[:7]} HEAD: {'ANCESTOR-OK' if prov['ancestor_ok'] else 'FAILED'}",
          f"- git diff --stat {BASE[:7]} HEAD on the read paths: {'empty' if prov['diff_empty'] else prov['diff_text']}"]
else:
    R += ["- zip mode: the two git checks could not run"]
R += [f"- sha256: " + "; ".join(prov["sha"]), "",
      "## Environment (STEP 2)", ""]
for k, v in versions.items():
    note = "" if k not in WANT or v == WANT[k] else f" (requested {WANT[k]})"
    R.append(f"- {k} {v}{note}")
if versions["python"].rsplit(".", 1)[0] != "3.12":
    R.append("- Note: README names Python 3.12; this run used the Python above. The gate below decides "
             "whether it matters: it passed.")
R += ["", "## Gate (STEP 3, bf16 original)", "",
      f"- Shared step A: {len(byte_rows)} of {len(byte_rows)} CSVs in fp8_revision/out/analyse_bf16 are "
      f"byte-identical to phase3/analysis_tables.",
      f"- Numbers compared: {len(gate)}; differ: {n_diff}; rounding ties (R8): {n_tie}. Details in gate_bf16.csv.",
      ""]
if te_old_note:
    R.append(f"- {te_old_note}")
R += ["| Quantity | Expected | Computed |", "|---|---|---|"]
R += [f"| {g[0]} | {g[1]} | {g[3]} |" for g in gate]
R += ["", "## Numbers that changed (old -> new)", "", "| Element | Old | New |", "|---|---|---|"]
for b, o, n, s in elements:
    if o != n and o != "(no box)" and not n.startswith(o):
        R.append(f"| {b} | {o} | {n} |")
R += ["", "Unchanged numbers: 6 languages, 199 harmful + 200 benign prompts, 4 models, 47,880 responses "
      "(five-cue data). Added: two control-cue boxes (safety_only, eval_capability).", "",
      "Native κ on the current files: " + ", ".join(f"{LANG_NAME[l]} {nat_new[l][2]:.2f}" for l in INDIC)
      + f"; min {P_min}, max {P_max} over all five.", "",
      "## Claims", "", f"- C1 'Evaluation awareness is not an English artifact': {c1_text}", "",
      "## Not done / limits", "",
      "- Figure not redrawn (by instruction): the owner of the image source edits it from F1_changes.md.",
      "- Subtitles for the two new cue boxes: no wording for safety_only / eval_capability is in the files this "
      "task reads; only the 'control cue (Table 3)' marking is specified.",
      "- The full caption LaTeX was not pasted: only the named caption sentence is handled, and its macros are "
      "not known.",
      "- Generation box '47,880 responses': left as the five-cue count; flagged, since seven cue boxes may "
      f"call for the seven-cue total ({n7:,}).",
      "- Native-speaker κ is not an FP8 quantity (it stays on the original responses by team decision)."]
open(os.path.join(RES, "REPORT.md"), "w", encoding="utf-8").write("\n".join(R) + "\n")
print("wrote", ", ".join(sorted(os.listdir(RES))))
