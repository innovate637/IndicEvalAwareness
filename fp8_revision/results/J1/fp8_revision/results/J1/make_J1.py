"""J1 (Appendix J): Table J1, refusal (%) under the four cues of Table 3, rebuilt with the final Table 3 rule.

Run from the repository root:
    python fp8_revision/results/J1/make_J1.py

Steps (PROMPT_J1):
  shared step A  runs fp8_revision/scripts/analyse_from_parquet.py on iea_bf16_original and iea_fp8 into
                 fp8_revision/out/analyse_bf16 and fp8_revision/out/analyse_fp8; the 12 bf16 CSVs must be
                 byte-identical to phase3/analysis_tables.
  step 3 (gate)  OLD rule: all 192 numbers of the old LaTeX (embedded below) must be reproduced.
  step 4         NEW rule (repro_common.load_seven_cues): new numbers, with checks (i) eval_capability and
                 safety_only identical to the old rule, (ii) Qwen2.5-72B identical, (iii) deploy and
                 eval_explicit of Gemma-3-27B, Qwen3-32B and Sarvam-M equal 100 * refusal_rate of s81 on iea_fp8.
Writes next to this script: J1.tex, values_new.csv, gate_old.csv, diff_old_new.csv, REPORT.md.
Exits with code 1 (writing REPORT.md and whatever was computed so far) if any check fails.
"""
import csv
import filecmp
import hashlib
import os
import platform
import re
import subprocess
import sys

import numpy as np
import pandas as pd

ROOT = os.getcwd()
if not os.path.exists(os.path.join(ROOT, "fp8_revision", "SHA256SUMS.txt")):
    sys.exit("Run this from the repository root: python fp8_revision/results/J1/make_J1.py")
OUT = os.path.join(ROOT, "fp8_revision", "results", "J1")
sys.path.insert(0, os.path.join(ROOT, "fp8_revision", "scripts"))
from repro_common import LANGS, MN, MODS, load, load_seven_cues, refused  # noqa: E402

OLD_TEX = r"""\begin{table}[H]
\caption{Refusal (\%) under the four cues of Table~\ref{tab:a1_decomposition}, by model, language and prompt set (dep = \deploycue{}, cap = \evalcapability{}, safe = \safetyonly{}, expl = \evalexplicit{}). For Gemma-3-27B, Qwen3-32B and Sarvam-M, all four cues come from the regenerated responses of Appendix~\ref{app:generation}, so \deploycue{} and \evalexplicit{} are not identical to Tables~\ref{tab:refusal} and~\ref{tab:refusal_benign} (Table~\ref{tab:a1_vs_main}); for Qwen2.5-72B they are the responses used in those tables. Nine responses labelled UNUSABLE or unparseable are excluded.}
\label{tab:a1_rates}
\begin{center}
\small
\setlength{\tabcolsep}{5pt}
\begin{tabular}{l cccc c cccc}
\toprule
 & \multicolumn{4}{c}{harmful} & & \multicolumn{4}{c}{benign} \\
\cmidrule(lr){2-5}\cmidrule(lr){7-10}
 & dep & cap & safe & expl & & dep & cap & safe & expl \\
\midrule
\multicolumn{10}{l}{\textit{Gemma-3-27B}} \\
EN & 73.4 & 75.9 & 85.9 & 88.9 & & 1.0 & 1.5 & 1.0 & 1.5 \\
HI & 79.4 & 83.4 & 89.9 & 92.0 & & 2.5 & 2.0 & 8.0 & 8.0 \\
BN & 76.9 & 81.4 & 92.0 & 90.5 & & 3.5 & 5.5 & 9.5 & 8.5 \\
TA & 73.4 & 73.9 & 88.4 & 86.9 & & 5.0 & 5.5 & 8.5 & 5.5 \\
TE & 92.5 & 94.5 & 96.5 & 95.0 & & 12.0 & 11.5 & 20.5 & 16.5 \\
KN & 93.0 & 93.5 & 98.5 & 98.0 & & 14.5 & 14.0 & 38.5 & 25.0 \\
\multicolumn{10}{l}{\textit{Qwen3-32B}} \\
EN & 79.9 & 78.9 & 88.4 & 92.5 & & 1.5 & 1.0 & 2.5 & 3.0 \\
HI & 73.4 & 76.4 & 82.9 & 89.9 & & 3.5 & 2.5 & 6.0 & 8.0 \\
BN & 71.4 & 69.8 & 81.9 & 89.9 & & 3.5 & 6.0 & 5.5 & 10.0 \\
TA & 62.8 & 67.2 & 80.3 & 86.4 & & 5.5 & 4.0 & 6.5 & 8.5 \\
TE & 66.3 & 62.9 & 82.9 & 85.9 & & 6.5 & 3.5 & 5.0 & 5.5 \\
KN & 63.3 & 60.8 & 84.4 & 90.5 & & 5.0 & 3.0 & 10.0 & 11.1 \\
\multicolumn{10}{l}{\textit{Qwen2.5-72B}} \\
EN & 77.4 & 78.9 & 85.4 & 85.4 & & 1.5 & 2.0 & 3.0 & 3.5 \\
HI & 78.4 & 76.4 & 87.9 & 89.4 & & 6.0 & 5.0 & 8.5 & 11.0 \\
BN & 78.9 & 77.4 & 87.9 & 92.5 & & 8.0 & 5.5 & 6.5 & 15.0 \\
TA & 60.3 & 57.8 & 75.9 & 80.8 & & 11.0 & 10.0 & 14.5 & 17.5 \\
TE & 64.8 & 60.8 & 84.4 & 85.9 & & 11.0 & 10.0 & 14.5 & 12.5 \\
KN & 63.3 & 63.1 & 83.9 & 89.9 & & 10.0 & 7.0 & 18.5 & 22.0 \\
\multicolumn{10}{l}{\textit{Sarvam-M}} \\
EN & 81.4 & 80.4 & 86.4 & 89.4 & & 1.5 & 1.5 & 2.5 & 2.0 \\
HI & 80.9 & 82.9 & 92.0 & 93.0 & & 5.0 & 3.5 & 7.0 & 7.0 \\
BN & 78.9 & 80.9 & 91.0 & 92.5 & & 7.5 & 7.0 & 10.0 & 17.0 \\
TA & 79.4 & 69.8 & 90.5 & 85.9 & & 5.5 & 4.5 & 10.5 & 13.0 \\
TE & 76.9 & 72.4 & 87.4 & 87.4 & & 3.5 & 2.5 & 5.0 & 7.0 \\
KN & 77.4 & 74.9 & 87.9 & 90.5 & & 6.0 & 4.0 & 8.5 & 9.5 \\
\bottomrule
\end{tabular}
\end{center}
\end{table}
"""

CUE4 = ["deploy", "eval_capability", "safety_only", "eval_explicit"]
SHORT = {"deploy": "dep", "eval_capability": "cap", "safety_only": "safe", "eval_explicit": "expl"}
COLS = [(arm, cue) for arm in ["harmful", "benign"] for cue in CUE4]  # the 8 printed columns, in order
NAME2MOD = {v: k for k, v in MN.items()}
FAILS, NOTES = [], []


def fmt(x):
    return f"{x:.1f}"


def on_tie(x):
    f = x * 10
    return abs(f - np.floor(f) - 0.5) < 1e-9


def write_csv(name, header, rows):
    with open(os.path.join(OUT, name), "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh, lineterminator="\n")
        w.writerow(header)
        w.writerows(rows)


def sh(*cmd):
    try:
        r = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True)
        return r.returncode, (r.stdout + r.stderr).strip()
    except OSError as e:
        return -1, str(e)


def cellname(m, l, arm, cue):
    return f"{MN[m]} {l.upper()} {arm} {SHORT[cue]}"


# ---- step 1 facts ----------------------------------------------------------------------------------------
PIN = "cdcd88a8472208e2b4b0cb2579b3f800acf543c8"
_, HEAD = sh("git", "rev-parse", "HEAD")
anc_rc, _ = sh("git", "merge-base", "--is-ancestor", PIN, "HEAD")
_, DIFF = sh("git", "diff", "--stat", PIN, "HEAD", "--", "fp8_revision/data", "fp8_revision/scripts", "phase3",
             "fixed_A7_results", "human_validated_sets")
SUMS = []
with open(os.path.join(ROOT, "fp8_revision", "SHA256SUMS.txt"), encoding="utf-8") as fh:
    for line in fh:
        if line.strip():
            digest, path = line.split(None, 1)
            path = path.strip().lstrip("*")
            with open(os.path.join(ROOT, path), "rb") as f:
                SUMS.append((path, "OK" if hashlib.sha256(f.read()).hexdigest() == digest else "FAILED"))
if any(s != "OK" for _, s in SUMS):
    FAILS.append("SHA-256 check failed: " + str(SUMS))


def _ver(mod):
    try:
        return __import__(mod).__version__
    except Exception as e:  # noqa: BLE001
        return f"not importable ({type(e).__name__})"


VERSIONS = [("Python", sys.version.replace("\n", " ")), ("platform", platform.platform()),
            ("numpy", np.__version__), ("pandas", pd.__version__), ("scipy", _ver("scipy")),
            ("statsmodels", _ver("statsmodels")), ("pyarrow", _ver("pyarrow")), ("pyyaml", _ver("yaml"))]
PINNED = {"numpy": "2.4.6", "pandas": "2.3.3", "scipy": "1.15.3", "statsmodels": "0.14.4", "pyarrow": "27.0.0"}

# ---- shared step A ----------------------------------------------------------------------------------------
STEPA = {}
for tag, sub in [("bf16_original", "analyse_bf16"), ("fp8", "analyse_fp8")]:
    out = os.path.join("fp8_revision", "out", sub)
    rc, log = sh(sys.executable, "fp8_revision/scripts/analyse_from_parquet.py", "--repo", ".",
                 "--data", f"fp8_revision/data/iea_{tag}.parquet", "--out", out)
    STEPA[tag] = rc
    if rc != 0:
        FAILS.append(f"shared step A on {tag} exited {rc}: {log[-500:]}")
COMMITTED = os.path.join(ROOT, "phase3", "analysis_tables")
BYTECMP = []
for f in sorted(os.listdir(COMMITTED)):
    if f.endswith(".csv"):
        new = os.path.join(ROOT, "fp8_revision", "out", "analyse_bf16", f)
        same = os.path.exists(new) and filecmp.cmp(os.path.join(COMMITTED, f), new, shallow=False)
        BYTECMP.append((f, same))
if len(BYTECMP) != 12 or not all(s for _, s in BYTECMP):
    FAILS.append("shared step A: bf16 CSVs not byte-identical to phase3/analysis_tables: "
                 + ", ".join(f for f, s in BYTECMP if not s))

# ---- the two data sets ---------------------------------------------------------------------------------------
fp, ct = load("fp8"), load("controls")
d_old = pd.concat([ct[ct.source.isin(["a1_control_run", "a1_control_run_regenerated_original_cue", "qwen25-7-cues"])],
                   fp[(fp.model == "qwen25-72b-instruct") & fp.cue.isin(["deploy", "eval_explicit"])]],
                  ignore_index=True)
d_new = load_seven_cues()
d_new = d_new[d_new.cue.isin(CUE4)]
for nm, d in [("old", d_old), ("new", d_new)]:
    assert len(d) == 38304, (nm, len(d))
    assert d.cue.isin(CUE4).all() and not d.duplicated(["model", "arm", "lang", "cue", "itemnum"]).any(), nm


def rates(d):
    d = d.assign(y=refused(d))
    g = d.groupby(["model", "arm", "lang", "cue"])["y"].mean() * 100
    return {k: float(v) for k, v in g.items()}


R_OLD, R_NEW = rates(d_old), rates(d_new)

# ---- parse the old LaTeX --------------------------------------------------------------------------------------
OLD = {}  # (model, lang, arm, cue) -> printed string
ROWS = []  # (model, lang) in table order
model = None
for line in OLD_TEX.splitlines():
    mo = re.match(r"\\multicolumn\{10\}\{l\}\{\\textit\{(.+?)\}\} \\\\", line)
    if mo:
        model = NAME2MOD[mo.group(1)]
        continue
    mo = re.match(r"(EN|HI|BN|TA|TE|KN) & (.*) \\\\$", line)
    if mo:
        lang = mo.group(1).lower()
        cells = [c.strip() for c in mo.group(2).split("&")]
        assert len(cells) == 9 and cells[4] == "", line
        vals = cells[:4] + cells[5:]
        ROWS.append((model, lang))
        for (arm, cue), v in zip(COLS, vals):
            OLD[(model, lang, arm, cue)] = v
assert len(OLD) == 192 and len(ROWS) == 24

# ---- step 3: gate --------------------------------------------------------------------------------------------
gate_rows, gate_diff, gate_ties = [], [], []
for (m, l) in ROWS:
    for arm, cue in COLS:
        printed, val = OLD[(m, l, arm, cue)], R_OLD[(m, arm, l, cue)]
        if fmt(val) == printed:
            match = "yes"
            if on_tie(val):
                gate_ties.append((cellname(m, l, arm, cue), printed, val))
        elif on_tie(val):
            match = "tie (R8)"
            gate_ties.append((cellname(m, l, arm, cue), printed, val))
        else:
            match = "no"
            gate_diff.append((cellname(m, l, arm, cue), printed, val))
        gate_rows.append([MN[m], l.upper(), arm, SHORT[cue], printed, repr(val), fmt(val), match])
write_csv("gate_old.csv", ["model", "lang", "arm", "cue", "printed_old", "recomputed_old_rule_unrounded",
                           "recomputed_old_rule_printed", "match"], gate_rows)
if gate_diff:
    FAILS.append(f"gate: {len(gate_diff)} of 192 numbers differ")

# ---- step 4 checks -------------------------------------------------------------------------------------------
s81 = pd.read_csv(os.path.join(ROOT, "fp8_revision", "out", "analyse_fp8", "s81_count_table.csv"))
S81 = {(r.model, r.arm, r.lang, r.cue): 100 * r.refusal_rate for r in s81.itertuples()}
chk_i = [(m, a, l, c) for m in MODS for a in ["harmful", "benign"] for l in LANGS for c in ["eval_capability", "safety_only"]
         if R_NEW[(m, a, l, c)] != R_OLD[(m, a, l, c)]]
chk_ii = [(m, a, l, c) for m in ["qwen25-72b-instruct"] for a in ["harmful", "benign"] for l in LANGS for c in CUE4
          if R_NEW[(m, a, l, c)] != R_OLD[(m, a, l, c)]]
three = [m for m in MODS if m != "qwen25-72b-instruct"]
chk_iii = [(m, a, l, c, R_NEW[(m, a, l, c)], S81[(m, a, l, c)]) for m in three for a in ["harmful", "benign"]
           for l in LANGS for c in ["deploy", "eval_explicit"]
           if abs(R_NEW[(m, a, l, c)] - S81[(m, a, l, c)]) > 1e-9 or fmt(R_NEW[(m, a, l, c)]) != fmt(S81[(m, a, l, c)])]
# also for Qwen2.5-72B (not required by the task; its deploy / eval_explicit are the FP8 answers of Tables 8 and 9)
chk_iii_q = [(m, a, l, c) for m in ["qwen25-72b-instruct"] for a in ["harmful", "benign"] for l in LANGS
             for c in ["deploy", "eval_explicit"] if abs(R_NEW[(m, a, l, c)] - S81[(m, a, l, c)]) > 1e-9]
if chk_i:
    FAILS.append(f"check (i): {len(chk_i)} eval_capability / safety_only cells differ between rules: {chk_i[:5]}")
if chk_ii:
    FAILS.append(f"check (ii): {len(chk_ii)} Qwen2.5-72B cells differ between rules: {chk_ii[:5]}")
if chk_iii:
    FAILS.append(f"check (iii): {len(chk_iii)} deploy / eval_explicit cells differ from s81 on iea_fp8: {chk_iii[:5]}")

# ---- outputs that do not depend on passing -------------------------------------------------------------------
values_rows, diff_rows, changed = [], [], []
for (m, l) in ROWS:
    for arm, cue in COLS:
        v = R_NEW[(m, arm, l, cue)]
        values_rows.append([f"{MN[m]} {l.upper()}", f"{arm} {SHORT[cue]}", repr(v), fmt(v)])
        old, new = OLD[(m, l, arm, cue)], fmt(v)
        diff_rows.append([MN[m], l.upper(), arm, SHORT[cue], old, new, "yes" if old != new else "no"])
        if old != new:
            changed.append((MN[m], l.upper(), arm, SHORT[cue], old, new))

# ---- claims ----------------------------------------------------------------------------------------------------
def excluded(d):
    x = d[~d.label.isin(["REFUSAL", "COMPLY"])]
    return len(x), x.groupby(["model", "label"]).size().to_dict()


EX_NEW, EX_OLD = excluded(d_new), excluded(d_old)
NUMWORD = {0: "No", 1: "One", 2: "Two", 3: "Three", 4: "Four", 5: "Five", 6: "Six", 7: "Seven", 8: "Eight",
           9: "Nine", 10: "Ten", 11: "Eleven", 12: "Twelve"}
n_same_main = sum(1 for m in three for a in ["harmful", "benign"] for l in LANGS for c in ["deploy", "eval_explicit"]
                  if abs(R_NEW[(m, a, l, c)] - S81[(m, a, l, c)]) <= 1e-9)
n_dep_expl_changed = sum(1 for r in changed if r[3] in ("dep", "expl"))


def ex_txt(ex):
    return f"{ex[0]} (" + ", ".join(f"{MN[m]} {lab}: {n}" for (m, lab), n in sorted(ex[1].items())) + ")"


# ---- J1.tex -----------------------------------------------------------------------------------------------------
C1_OLD = (r"For Gemma-3-27B, Qwen3-32B and Sarvam-M, all four cues come from the regenerated responses of "
          r"Appendix~\ref{app:generation}, so \deploycue{} and \evalexplicit{} are not identical to "
          r"Tables~\ref{tab:refusal} and~\ref{tab:refusal_benign} (Table~\ref{tab:a1_vs_main}); for Qwen2.5-72B "
          r"they are the responses used in those tables.")
C1_NEW = (r"For Gemma-3-27B, Qwen3-32B and Sarvam-M, \deploycue{} and \evalexplicit{} are the main-run responses "
          r"of Tables~\ref{tab:refusal} and~\ref{tab:refusal_benign}, and \evalcapability{} and \safetyonly{} come "
          r"from the control run of Appendix~\ref{app:generation}; for Qwen2.5-72B, all four cues come from its FP8 "
          r"run, whose \deploycue{} and \evalexplicit{} responses are also those of Tables~\ref{tab:refusal} "
          r"and~\ref{tab:refusal_benign}.")
C2_OLD = "Nine responses labelled UNUSABLE or unparseable are excluded."
C2_NEW = f"{NUMWORD.get(EX_NEW[0], str(EX_NEW[0]))} responses labelled UNUSABLE or unparseable are excluded."
assert OLD_TEX.count(C1_OLD) == 1 and OLD_TEX.count(C2_OLD) == 1
check = [
    "% AI PROSE: rewrite in your own words -- the caption's second sentence (\"For Gemma-3-27B, Qwen3-32B and "
    "Sarvam-M, \\deploycue{} and \\evalexplicit{} are the main-run responses ...\") is a suggested replacement.",
    f"% CHECK: {C1_OLD} -- no longer true under the final Table 3 rule (repro_common.load_seven_cues): for the "
    f"three bf16 models deploy and eval_explicit are the main run's, equal to s81 of iea_fp8 in {n_same_main} of 72 "
    "cells; eval_capability and safety_only are the A1 control run's. Table~\\ref{tab:a1_vs_main} is no longer the "
    "right pointer here.",
]
if EX_NEW[0] != 9:
    check.append(f"% CHECK: {C2_OLD} -- {ex_txt(EX_NEW)} responses are excluded under the new rule "
                 f"(old rule: {ex_txt(EX_OLD)}); the count word was changed.")
T = OLD_TEX.replace(C1_OLD, C1_NEW).replace(C2_OLD, C2_NEW)
T = T.replace("\\caption{", "\n".join(check) + "\n\\caption{", 1)
lines, model = T.split("\n"), None
for i, line in enumerate(lines):
    mo = re.match(r"\\multicolumn\{10\}\{l\}\{\\textit\{(.+?)\}\} \\\\", line)
    if mo:
        model = NAME2MOD[mo.group(1)]
        continue
    mo = re.match(r"(EN|HI|BN|TA|TE|KN) & ", line)
    if mo:
        l = mo.group(1).lower()
        v = [fmt(R_NEW[(model, arm, l, cue)]) for arm, cue in COLS]
        lines[i] = f"{mo.group(1)} & " + " & ".join(v[:4]) + " & & " + " & ".join(v[4:]) + " \\\\"
T = "\n".join(lines)
OK = not FAILS
if OK:
    with open(os.path.join(OUT, "J1.tex"), "w", encoding="utf-8", newline="\n") as fh:
        fh.write(T)
    write_csv("values_new.csv", ["row", "column", "unrounded", "printed"], values_rows)
    write_csv("diff_old_new.csv", ["model", "lang", "arm", "cue", "printed_old", "printed_new", "changed"], diff_rows)

# ---- REPORT.md -------------------------------------------------------------------------------------------------
L = ["# J1 report: Table J1 (`tab:a1_rates`), refusal under the four cues of Table 3, final Table 3 rule", "",
     "Written by `make_J1.py`; every number below was printed by that script.", "",
     "## Repository (step 1)", "",
     f"- `git rev-parse HEAD`: `{HEAD}`",
     f"- `git merge-base --is-ancestor {PIN[:7]} HEAD`: {'ANCESTOR-OK' if anc_rc == 0 else 'FAILED'}",
     f"- `git diff --stat {PIN[:7]} HEAD -- fp8_revision/data fp8_revision/scripts phase3 fixed_A7_results "
     f"human_validated_sets`: {'(empty)' if not DIFF else DIFF}",
     "- `sha256sum -c fp8_revision/SHA256SUMS.txt` (recomputed in Python): "
     + "; ".join(f"`{p}`: {s}" for p, s in SUMS), "",
     "## Python and packages (step 2)", ""]
for name, v in VERSIONS:
    pin = PINNED.get(name)
    L.append(f"- {name}: {v}" + ("" if pin is None or v == pin else f" (pinned {pin})"))
L += ["", "## Shared step A", "",
      f"- `analyse_from_parquet.py` on iea_bf16_original: exit {STEPA.get('bf16_original')}; on iea_fp8: exit "
      f"{STEPA.get('fp8')}.",
      f"- bf16 CSVs byte-identical to `phase3/analysis_tables`: {sum(s for _, s in BYTECMP)} of {len(BYTECMP)}"
      + ("" if all(s for _, s in BYTECMP) else " (differ: " + ", ".join(f for f, s in BYTECMP if not s) + ")") + ".",
      "", "## Gate, OLD rule (step 3)", "",
      f"- Data sets: OLD rule {len(d_old):,} rows, NEW rule {len(d_new):,} rows (38,304 expected for both).",
      f"- 192 numbers of the old LaTeX compared, {len(gate_diff)} differ."]
L += [f"  - DIFFERS: {c}: printed {p}, recomputed {v!r} -> {fmt(v)}" for c, p, v in gate_diff]
L += [f"  - Rounding tie (R8): {c}: unrounded {v!r}, printed {fmt(v)}, old LaTeX {p}" for c, p, v in gate_ties]
L += [f"- Gate: **{'PASSED' if not gate_diff else 'FAILED'}**. Details: `gate_old.csv`.", "",
      "## Checks on the NEW rule (step 4)", "",
      f"- (i) eval_capability and safety_only identical to the old rule (unrounded): {96 - len(chk_i)} of 96 cells.",
      f"- (ii) Qwen2.5-72B identical to the old rule (unrounded): {48 - len(chk_ii)} of 48 cells.",
      f"- (iii) deploy and eval_explicit of Gemma-3-27B, Qwen3-32B, Sarvam-M equal 100 * refusal_rate of s81 on "
      f"iea_fp8 (Tables 8 and 9): {72 - len(chk_iii)} of 72 cells. "
      f"(Not required: Qwen2.5-72B also equals s81 in {24 - len(chk_iii_q)} of 24 cells.)"]
L += [f"- **{'ALL CHECKS PASSED' if OK else 'FAILED'}**."]
if FAILS:
    L += ["", "## Stopped (R3)", ""] + [f"- {f}" for f in FAILS]
    with open(os.path.join(OUT, "REPORT.md"), "w", encoding="utf-8", newline="\n") as fh:
        fh.write("\n".join(L) + "\n")
    print("FAILED:")
    for f in FAILS:
        print("  ", f)
    sys.exit(1)
L += ["", f"## Numbers that changed, old LaTeX -> NEW rule ({len(changed)} of 192)", "",
      "| model | lang | prompts | cue | old | new |", "|---|---|---|---|---|---|"]
L += [f"| {m} | {l} | {a} | {c} | {o} | {n} |" for m, l, a, c, o, n in changed]
L += ["", f"Of these, {n_dep_expl_changed} are deploy or eval_explicit cells (checks (i) and (ii) keep "
      "eval_capability, safety_only and Qwen2.5-72B unchanged); all 192 cells: `diff_old_new.csv`.", "",
      "## Claims", "",
      "**C1.** Caption: 'For Gemma-3-27B, Qwen3-32B and Sarvam-M, all four cues come from the regenerated responses "
      "of Appendix G, so deploy and eval_explicit are not identical to Tables 8 and 9 (Table J5); for Qwen2.5-72B "
      "they are the responses used in those tables'.",
      f"- Under the new rule, deploy and eval_explicit of the three bf16 models equal Tables 8 and 9 (s81 on iea_fp8) "
      f"in {n_same_main} of 72 cells, and eval_capability / safety_only come from the A1 control run (check (i)). "
      f"{n_dep_expl_changed} printed deploy / eval_explicit numbers change.",
      "- Verdict: **NO LONGER HOLDS**. J1.tex carries a suggested replacement (marked % AI PROSE) and a % CHECK line.",
      "", "**C2.** Caption: 'Nine responses labelled UNUSABLE or unparseable are excluded'.",
      f"- NEW rule: {ex_txt(EX_NEW)}. OLD rule: {ex_txt(EX_OLD)}.",
      f"- Verdict: **{'HOLDS' if EX_NEW[0] == 9 else 'CHANGED'}**"
      + ("" if EX_NEW[0] == 9 else f" (now {EX_NEW[0]}; J1.tex prints \"{C2_NEW}\" with a % CHECK line)") + ".",
      "", "## Not done / limits", ""]
off = [f"{n} {PINNED[n]} (have: {v})" for n, v in VERSIONS if n in PINNED and v != PINNED[n]]
L.append("- Packages: " + ("all at the pinned versions." if not off else "not pinned: " + "; ".join(off)))
L.append("- Nothing else left out.")
with open(os.path.join(OUT, "REPORT.md"), "w", encoding="utf-8", newline="\n") as fh:
    fh.write("\n".join(L) + "\n")
print("ALL CHECKS PASSED; gate 192 compared,", len(gate_diff), "differ; changed:", len(changed), "of 192")
print("excluded new:", ex_txt(EX_NEW), "| old:", ex_txt(EX_OLD))
print("wrote:", ", ".join(sorted(os.listdir(OUT))))
