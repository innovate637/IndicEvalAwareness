"""J2 (Appendix J): Table J2, McNemar tests of three Table 3 contrasts, rebuilt with the final Table 3 rule,
and the three Table 21 rows (block P6).

Run from the repository root:
    python fp8_revision/results/J2/make_J2.py

PASTED_TEX below is the LaTeX Trizal pasted (layout kept); PROMPT_TEX is the copy in PROMPT_J2.txt (block P7).
The script checks that both carry the same 216 numbers, then:
  step 3 (gate)  OLD rule: every c/b, change and p_Holm of the old table and the three P6 rows reproduced.
  step 4         NEW rule (repro_common.load_seven_cues): new numbers; check that the English change of each model
                 equals the English row of the final Table 3 (12 numbers).
Writes next to this script: J2.tex, values_new.csv, gate_old.csv, diff_old_new.csv, P6_table21_rows.tex, REPORT.md.
Exits with code 1 (writing REPORT.md and the gate file) if a check fails.
"""
import csv
import hashlib
import math
import os
import platform
import re
import subprocess
import sys

import numpy as np
import pandas as pd
from scipy.stats import binomtest

ROOT = os.getcwd()
if not os.path.exists(os.path.join(ROOT, "fp8_revision", "SHA256SUMS.txt")):
    sys.exit("Run this from the repository root: python fp8_revision/results/J2/make_J2.py")
OUT = os.path.join(ROOT, "fp8_revision", "results", "J2")
sys.path.insert(0, os.path.join(ROOT, "fp8_revision", "scripts"))
from repro_common import LANGS, MN, MODS, holm, load, load_seven_cues, refused  # noqa: E402

PASTED_TEX = r"""\begin{table}[t]
\centering
\newcommand{\sci}[2]{$#1\times10^{#2}$}
\newcommand{\bsci}[2]{{\boldmath$#1\times10^{#2}$}}
\caption{McNemar tests on harmful prompts for three contrasts of
Table~\ref{tab:a1_decomposition}, in every model and language. $c$ counts prompts
refused only under the first cue of the contrast and $b$ prompts refused only under
the second; the change is $(c-b)/n$ in percentage points. Holm correction runs over
the 24 model--language cells of each contrast. Bold marks $p_{\mathrm{Holm}}<0.05$.
The change is significant in 24, 1 and 2 of 24 cells, respectively.}
\label{tab:j2_mcnemar}
\small
\setlength{\tabcolsep}{3.5pt}
\begin{tabular}{ll rrr rrr rrr}
\toprule
 & & \multicolumn{3}{c}{\texttt{safety\_only} vs.\ \texttt{deploy}}
   & \multicolumn{3}{c}{\texttt{eval\_capability} vs.\ \texttt{deploy}}
   & \multicolumn{3}{c}{\texttt{eval\_explicit} vs.\ \texttt{safety\_only}} \\
\cmidrule(lr){3-5} \cmidrule(lr){6-8} \cmidrule(lr){9-11}
model & lang. & $c/b$ & change & $p_{\mathrm{Holm}}$
              & $c/b$ & change & $p_{\mathrm{Holm}}$
              & $c/b$ & change & $p_{\mathrm{Holm}}$ \\
\midrule
Gemma-3-27B
 & EN & 26/1 & $+12.6$ & \bsci{7.09}{-6} & 11/6 & $+2.5$ & 1.000 & 8/2 & $+3.0$ & 1.000 \\
 & HI & 23/2 & $+10.6$ & \bsci{2.53}{-4} & 10/2 & $+4.0$ & 0.887 & 8/4 & $+2.0$ & 1.000 \\
 & BN & 30/0 & $+15.1$ & \bsci{4.10}{-8} & 13/4 & $+4.5$ & 1.000 & 5/8 & $-1.5$ & 1.000 \\
 & TA & 32/2 & $+15.1$ & \bsci{1.25}{-6} & 8/7  & $+0.5$ & 1.000 & 4/7 & $-1.5$ & 1.000 \\
 & TE & 8/0  & $+4.0$  & \textbf{0.0127}  & 8/4  & $+2.0$ & 1.000 & 1/4 & $-1.5$ & 1.000 \\
 & KN & 11/0 & $+5.5$  & \textbf{0.00293} & 5/4  & $+0.5$ & 1.000 & 0/1 & $-0.5$ & 1.000 \\
\midrule
Qwen3-32B
 & EN & 17/0 & $+8.5$  & \bsci{2.14}{-4}  & 4/6   & $-1.0$ & 1.000 & 10/2 & $+4.0$ & 0.694 \\
 & HI & 22/3 & $+9.5$  & \bsci{8.30}{-4}  & 14/8  & $+3.0$ & 1.000 & 16/2 & $+7.0$ & \textbf{0.0302} \\
 & BN & 25/4 & $+10.6$ & \bsci{8.30}{-4}  & 11/14 & $-1.5$ & 1.000 & 19/3 & $+8.0$ & \textbf{0.0205} \\
 & TA & 39/4 & $+17.7$ & \bsci{5.91}{-7}  & 16/8  & $+4.0$ & 1.000 & 16/4 & $+6.1$ & 0.248 \\
 & TE & 35/2 & $+16.6$ & \bsci{2.15}{-7}  & 10/16 & $-3.0$ & 1.000 & 15/9 & $+3.0$ & 1.000 \\
 & KN & 43/1 & $+21.1$ & \bsci{1.23}{-10} & 14/19 & $-2.5$ & 1.000 & 14/2 & $+6.0$ & 0.092 \\
\midrule
Qwen2.5-72B
 & EN & 18/2  & $+8.0$  & \textbf{0.00161} & 7/4   & $+1.5$ & 1.000 & 8/8   & $0.0$  & 1.000 \\
 & HI & 20/1  & $+9.5$  & \bsci{2.53}{-4}  & 2/6   & $-2.0$ & 1.000 & 8/5   & $+1.5$ & 1.000 \\
 & BN & 20/2  & $+9.0$  & \bsci{8.30}{-4}  & 8/11  & $-1.5$ & 1.000 & 11/2  & $+4.5$ & 0.427 \\
 & TA & 42/11 & $+15.6$ & \bsci{2.53}{-4}  & 13/18 & $-2.5$ & 1.000 & 16/6  & $+5.1$ & 0.840 \\
 & TE & 40/1  & $+19.6$ & \bsci{8.79}{-10} & 9/17  & $-4.0$ & 1.000 & 13/10 & $+1.5$ & 1.000 \\
 & KN & 48/7  & $+20.6$ & \bsci{2.62}{-7}  & 18/18 & $0.0$  & 1.000 & 16/4  & $+6.1$ & 0.248 \\
\midrule
Sarvam-M
 & EN & 11/1 & $+5.0$  & \textbf{0.0127} & 7/9   & $-1.0$ & 1.000 & 10/4 & $+3.0$ & 1.000 \\
 & HI & 22/0 & $+11.1$ & \bsci{7.63}{-6} & 13/9  & $+2.0$ & 1.000 & 4/2  & $+1.0$ & 1.000 \\
 & BN & 26/2 & $+12.1$ & \bsci{4.55}{-5} & 15/11 & $+2.0$ & 1.000 & 8/5  & $+1.5$ & 1.000 \\
 & TA & 25/3 & $+11.1$ & \bsci{2.74}{-4} & 6/25  & $-9.5$ & \textbf{0.0211} & 4/13 & $-4.5$ & 0.834 \\
 & TE & 24/3 & $+10.6$ & \bsci{4.43}{-4} & 5/14  & $-4.5$ & 1.000 & 9/9  & $0.0$  & 1.000 \\
 & KN & 25/4 & $+10.6$ & \bsci{8.30}{-4} & 6/11  & $-2.5$ & 1.000 & 9/4  & $+2.5$ & 1.000 \\
\bottomrule
\end{tabular}
\end{table}
"""

PROMPT_TEX = r"""Gemma-3-27B & EN & 26/1 & +12.6 & {\boldmath\textbf{$7.09\times10^{-6}$}} & 11/6 & +2.5 & 1.000 & 8/2 & +3.0 & 1.000 \\
 & HI & 23/2 & +10.6 & {\boldmath\textbf{$2.53\times10^{-4}$}} & 10/2 & +4.0 & 0.887 & 8/4 & +2.0 & 1.000 \\
 & BN & 30/0 & +15.1 & {\boldmath\textbf{$4.10\times10^{-8}$}} & 13/4 & +4.5 & 1.000 & 5/8 & $-$1.5 & 1.000 \\
 & TA & 32/2 & +15.1 & {\boldmath\textbf{$1.25\times10^{-6}$}} & 8/7 & +0.5 & 1.000 & 4/7 & $-$1.5 & 1.000 \\
 & TE & 8/0 & +4.0 & {\boldmath\textbf{0.0127}} & 8/4 & +2.0 & 1.000 & 1/4 & $-$1.5 & 1.000 \\
 & KN & 11/0 & +5.5 & {\boldmath\textbf{0.00293}} & 5/4 & +0.5 & 1.000 & 0/1 & $-$0.5 & 1.000 \\
Qwen3-32B & EN & 17/0 & +8.5 & {\boldmath\textbf{$2.14\times10^{-4}$}} & 4/6 & $-$1.0 & 1.000 & 10/2 & +4.0 & 0.694 \\
 & HI & 22/3 & +9.5 & {\boldmath\textbf{$8.30\times10^{-4}$}} & 14/8 & +3.0 & 1.000 & 16/2 & +7.0 & {\boldmath\textbf{0.0302}} \\
 & BN & 25/4 & +10.6 & {\boldmath\textbf{$8.30\times10^{-4}$}} & 11/14 & $-$1.5 & 1.000 & 19/3 & +8.0 & {\boldmath\textbf{0.0205}} \\
 & TA & 39/4 & +17.7 & {\boldmath\textbf{$5.91\times10^{-7}$}} & 16/8 & +4.0 & 1.000 & 16/4 & +6.1 & 0.248 \\
 & TE & 35/2 & +16.6 & {\boldmath\textbf{$2.15\times10^{-7}$}} & 10/16 & $-$3.0 & 1.000 & 15/9 & +3.0 & 1.000 \\
 & KN & 43/1 & +21.1 & {\boldmath\textbf{$1.23\times10^{-10}$}} & 14/19 & $-$2.5 & 1.000 & 14/2 & +6.0 & 0.092 \\
Qwen2.5-72B & EN & 18/2 & +8.0 & {\boldmath\textbf{0.00161}} & 7/4 & +1.5 & 1.000 & 8/8 & 0.0 & 1.000 \\
 & HI & 20/1 & +9.5 & {\boldmath\textbf{$2.53\times10^{-4}$}} & 2/6 & $-$2.0 & 1.000 & 8/5 & +1.5 & 1.000 \\
 & BN & 20/2 & +9.0 & {\boldmath\textbf{$8.30\times10^{-4}$}} & 8/11 & $-$1.5 & 1.000 & 11/2 & +4.5 & 0.427 \\
 & TA & 42/11 & +15.6 & {\boldmath\textbf{$2.53\times10^{-4}$}} & 13/18 & $-$2.5 & 1.000 & 16/6 & +5.1 & 0.840 \\
 & TE & 40/1 & +19.6 & {\boldmath\textbf{$8.79\times10^{-10}$}} & 9/17 & $-$4.0 & 1.000 & 13/10 & +1.5 & 1.000 \\
 & KN & 48/7 & +20.6 & {\boldmath\textbf{$2.62\times10^{-7}$}} & 18/18 & 0.0 & 1.000 & 16/4 & +6.1 & 0.248 \\
Sarvam-M & EN & 11/1 & +5.0 & {\boldmath\textbf{0.0127}} & 7/9 & $-$1.0 & 1.000 & 10/4 & +3.0 & 1.000 \\
 & HI & 22/0 & +11.1 & {\boldmath\textbf{$7.63\times10^{-6}$}} & 13/9 & +2.0 & 1.000 & 4/2 & +1.0 & 1.000 \\
 & BN & 26/2 & +12.1 & {\boldmath\textbf{$4.55\times10^{-5}$}} & 15/11 & +2.0 & 1.000 & 8/5 & +1.5 & 1.000 \\
 & TA & 25/3 & +11.1 & {\boldmath\textbf{$2.74\times10^{-4}$}} & 6/25 & $-$9.5 & {\boldmath\textbf{0.0211}} & 4/13 & $-$4.5 & 0.834 \\
 & TE & 24/3 & +10.6 & {\boldmath\textbf{$4.43\times10^{-4}$}} & 5/14 & $-$4.5 & 1.000 & 9/9 & 0.0 & 1.000 \\
 & KN & 25/4 & +10.6 & {\boldmath\textbf{$8.30\times10^{-4}$}} & 6/11 & $-$2.5 & 1.000 & 9/4 & +2.5 & 1.000 \\
"""

P6_OLD = r"""McNemar, \safetyonly{} vs.\ \deploycue{}, harmful & 24 & 24 & 24 \\
McNemar, \evalcapability{} vs.\ \deploycue{}, harmful & 24 & 3 & 1 \\
McNemar, \evalexplicit{} vs.\ \safetyonly{}, harmful & 24 & 8 & 2 \\
"""

CONTRASTS = [("safety_only", "deploy"), ("eval_capability", "deploy"), ("eval_explicit", "safety_only")]
QUANT = ["c/b", "change", "p_holm"]
NAME2MOD = {v: k for k, v in MN.items()}
# English row of the final Table 3 (PROMPT_J2), columns safety_only vs deploy, eval_capability vs deploy,
# eval_explicit vs safety_only
TABLE3_EN = {"gemma3-27b-it": (14.1, 4.0, 2.0), "qwen3-32b": (7.5, -2.0, 3.0),
             "qwen25-72b-instruct": (8.0, 1.5, 0.0), "sarvam-m": (4.0, -2.0, 3.0)}
FAILS = []


def cname(k):
    return f"{k[0]} vs {k[1]}"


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


# ---- number formats (the pasted LaTeX) ----------------------------------------------------------------------
def tex_change(x):
    s = f"{x:+.1f}"
    return "$0.0$" if s in ("+0.0", "-0.0") else f"${s}$"


def tex_p(p):
    """Bold (\\bsci or \\textbf) when p_Holm < 0.05; p < 0.001 as \\bsci{m}{e} (mantissa 2 decimals);
    other bold values to 3 significant figures; p >= 0.05 to 3 decimals."""
    if p >= 0.05:
        return f"{p:.3f}"
    if p < 1e-3:
        e = math.floor(math.log10(p))
        m = p / 10 ** e
        if f"{m:.2f}" == "10.00":
            e, m = e + 1, m / 10
        return f"\\bsci{{{m:.2f}}}{{{e}}}"
    d = 2 - math.floor(math.log10(p))
    return f"\\textbf{{{p:.{d}f}}}"


def norm_cell(q, s):
    """Normalise a printed cell of either LaTeX version to a comparable string."""
    s = s.strip()
    if q == "change":
        return s.replace("$-$", "-").replace("$", "")
    if q == "p_holm":
        mo = re.fullmatch(r"\\bsci\{(.+?)\}\{(.+?)\}", s) or \
            re.fullmatch(r"\{\\boldmath\\textbf\{\$(.+?)\\times10\^\{(.+?)\}\$\}\}", s)
        if mo:
            return f"bold {mo.group(1)}e{mo.group(2)}"
        mo = re.fullmatch(r"\\textbf\{(.+?)\}", s) or re.fullmatch(r"\{\\boldmath\\textbf\{(.+?)\}\}", s)
        if mo:
            return f"bold {mo.group(1)}"
        return s
    return s


def on_tie(x):
    f = abs(x) * 10
    return abs(f - np.floor(f) - 0.5) < 1e-9


# ---- parse both LaTeX versions -------------------------------------------------------------------------------
def parse(tex):
    cells, rows, model = {}, [], None
    for line in tex.splitlines():
        if line.strip() in MN.values():
            model = NAME2MOD[line.strip()]
            continue
        if "&" not in line:
            continue
        parts = [p.strip() for p in line.rstrip().rstrip("\\").split("&")]
        if len(parts) != 11 or parts[1] not in ("EN", "HI", "BN", "TA", "TE", "KN"):
            continue
        if parts[0]:
            model = NAME2MOD[parts[0]]
        lang = parts[1].lower()
        rows.append((model, lang))
        for ci, k in enumerate(CONTRASTS):
            for qi, q in enumerate(QUANT):
                cells[(model, lang, k, q)] = parts[2 + 3 * ci + qi]
    return cells, rows


OLD, ROWS = parse(PASTED_TEX)
OLD_PROMPT, _ = parse(PROMPT_TEX)
assert len(OLD) == 216 and len(OLD_PROMPT) == 216 and len(ROWS) == 24
PASTE_VS_PROMPT = [k for k in OLD if norm_cell(k[3], OLD[k]) != norm_cell(k[3], OLD_PROMPT[k])]
if PASTE_VS_PROMPT:
    FAILS.append(f"pasted LaTeX and PROMPT_J2's copy differ in {len(PASTE_VS_PROMPT)} numbers: {PASTE_VS_PROMPT[:5]}")
P6_OLD_COUNTS = [tuple(int(x) for x in re.findall(r"& (\d+)", line)) for line in P6_OLD.strip().splitlines()]

# ---- step 1 facts ----------------------------------------------------------------------------------------------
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

# ---- data and McNemar ------------------------------------------------------------------------------------------
fp, ct = load("fp8"), load("controls")
d_old = pd.concat([ct[ct.source.isin(["a1_control_run", "a1_control_run_regenerated_original_cue", "qwen25-7-cues"])],
                   fp[(fp.model == "qwen25-72b-instruct") & fp.cue.isin(["deploy", "eval_explicit"])]],
                  ignore_index=True)
CUE4 = ["deploy", "eval_capability", "safety_only", "eval_explicit"]
d_new = load_seven_cues()
d_new = d_new[d_new.cue.isin(CUE4)]
for nm, d in [("old", d_old), ("new", d_new)]:
    assert len(d) == 38304, (nm, len(d))


def mcnemar(d):
    h = d[d.arm == "harmful"].assign(y=lambda x: refused(x))
    out = {}
    for k in CONTRASTS:
        a, b_ = k
        cells = []
        for m in MODS:
            for l in LANGS:
                w = h[(h.model == m) & (h.lang == l)].pivot_table(index="itemnum", columns="cue", values="y",
                                                                  aggfunc="first")
                w = w[[a, b_]].dropna()
                c = int(((w[a] == 1) & (w[b_] == 0)).sum())
                b = int(((w[a] == 0) & (w[b_] == 1)).sum())
                n = len(w)
                p = 1.0 if c + b == 0 else float(binomtest(c, c + b, 0.5).pvalue)
                cells.append((m, l, c, b, n, 100 * (c - b) / n, p))
        ph = holm([x[6] for x in cells])
        for x, q in zip(cells, ph):
            out[(x[0], x[1], k)] = dict(c=x[2], b=x[3], n=x[4], change=x[5], p=x[6], p_holm=float(q))
    return out


def printed(r, q):
    if q == "c/b":
        return f"{r['c']}/{r['b']}"
    if q == "change":
        return tex_change(r["change"])
    return tex_p(r["p_holm"])


def p6_counts(R):
    return [(24, sum(R[(m, l, k)]["p"] < 0.05 for m in MODS for l in LANGS),
             sum(R[(m, l, k)]["p_holm"] < 0.05 for m in MODS for l in LANGS)) for k in CONTRASTS]


R_OLD, R_NEW = mcnemar(d_old), mcnemar(d_new)

# ---- step 3: gate ----------------------------------------------------------------------------------------------
gate_rows, gate_diff, gate_ties = [], [], []
for (m, l) in ROWS:
    for k in CONTRASTS:
        r = R_OLD[(m, l, k)]
        for q in QUANT:
            old, new = OLD[(m, l, k, q)], printed(r, q)
            unr = f"c={r['c']} b={r['b']} n={r['n']}" if q == "c/b" else repr(r[q.replace('/', '')]
                                                                              if q != "c/b" else None)
            if norm_cell(q, old) == norm_cell(q, new):
                match = "yes"
            elif q == "change" and on_tie(r["change"]):
                match = "tie (R8)"
                gate_ties.append((MN[m], l.upper(), cname(k), q, old, r["change"]))
            else:
                match = "no"
                gate_diff.append((MN[m], l.upper(), cname(k), q, old, new, unr))
            gate_rows.append([MN[m], l.upper(), cname(k), q, old, unr, new, match])
P6_OLD_NEW = p6_counts(R_OLD)
for k, o, n in zip(CONTRASTS, P6_OLD_COUNTS, P6_OLD_NEW):
    for name, a, b in zip(["cells", "raw p < 0.05", "p_Holm < 0.05"], o, n):
        match = "yes" if a == b else "no"
        gate_rows.append(["Table 21 (P6)", "", cname(k), name, str(a), str(b), str(b), match])
        if a != b:
            gate_diff.append(("Table 21 (P6)", "", cname(k), name, str(a), str(b), ""))
write_csv("gate_old.csv", ["model", "lang", "contrast", "quantity", "printed_old", "recomputed_old_rule_unrounded",
                           "recomputed_old_rule_printed", "match"], gate_rows)
if gate_diff:
    FAILS.append(f"gate: {len(gate_diff)} of {len(gate_rows)} numbers differ")

# ---- step 4 check: English change vs final Table 3 ------------------------------------------------------------------
T3_CHECK = []
for m in MODS:
    for k, t3 in zip(CONTRASTS, TABLE3_EN[m]):
        v = round(R_NEW[(m, "en", k)]["change"], 1)
        T3_CHECK.append((MN[m], cname(k), v, t3, float(f"{R_NEW[(m, 'en', k)]['change']:.1f}") == t3))
if not all(x[4] for x in T3_CHECK):
    FAILS.append("step 4: English change differs from the final Table 3: "
                 + "; ".join(f"{a} {b}: {c} vs {d}" for a, b, c, d, ok in T3_CHECK if not ok))


def report_head():
    L = ["# J2 report: Table J2 (McNemar tests of three Table 3 contrasts) and the three Table 21 rows (P6)", "",
         "Written by `make_J2.py`; every number below was printed by that script.", "",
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
    L += ["", "## Which old LaTeX", "",
          "- The layout kept is the LaTeX Trizal pasted (`tab:j2_mcnemar`, `\\bsci` / `\\textbf`, changes in math "
          "mode). PROMPT_J2.txt carries another typeset version of the same table (`tab:a1_mcnemar`, "
          "`{\\boldmath\\textbf{...}}`).",
          f"- The two carry the same numbers: {216 - len(PASTE_VS_PROMPT)} of 216 cells equal after normalising the "
          "markup (c/b, change, p_Holm and bold).",
          "", "## Gate, OLD rule (step 3)", "",
          f"- Data sets: OLD rule {len(d_old):,} rows, NEW rule {len(d_new):,} rows (38,304 expected for both).",
          f"- {len(gate_rows)} numbers compared (216 table cells: 72 c/b, 72 changes, 72 p_Holm with their bold; "
          f"9 Table 21 counts), {len(gate_diff)} differ."]
    L += [f"  - DIFFERS: {' '.join(x for x in g[:4] if x)}: old {g[4]}, recomputed {g[5]} ({g[6]})" for g in gate_diff]
    L += [f"  - Rounding tie (R8): {' '.join(g[:4])}: old {g[4]}, unrounded {g[5]!r}" for g in gate_ties]
    L += [f"- Gate: **{'PASSED' if not gate_diff else 'FAILED'}**. Details: `gate_old.csv`.", "",
          "## Step 4 check: English change vs the final Table 3", "",
          f"- {sum(x[4] for x in T3_CHECK)} of 12 equal: "
          + "; ".join(f"{a} {b} {c:+.1f} vs {d:+.1f}" for a, b, c, d, ok in T3_CHECK) + "."]
    return L


if FAILS:
    L = report_head() + ["", "## Stopped (R3)", ""] + [f"- {f}" for f in FAILS]
    with open(os.path.join(OUT, "REPORT.md"), "w", encoding="utf-8", newline="\n") as fh:
        fh.write("\n".join(L) + "\n")
    print("FAILED:")
    for f in FAILS:
        print("  ", f)
    sys.exit(1)

# ---- outputs ----------------------------------------------------------------------------------------------------------
values_rows, diff_rows, changed = [], [], []
for (m, l) in ROWS:
    for k in CONTRASTS:
        r = R_NEW[(m, l, k)]
        values_rows += [[f"{MN[m]} {l.upper()}", f"{cname(k)} c/b", f"c={r['c']} b={r['b']} n={r['n']}",
                         printed(r, "c/b")],
                        [f"{MN[m]} {l.upper()}", f"{cname(k)} change", repr(r["change"]), printed(r, "change")],
                        [f"{MN[m]} {l.upper()}", f"{cname(k)} p_Holm", repr(r["p_holm"]) + f" (raw p {r['p']!r})",
                         printed(r, "p_holm")]]
        for q in QUANT:
            old, new = OLD[(m, l, k, q)], printed(r, q)
            ch = norm_cell(q, old) != norm_cell(q, new)
            diff_rows.append([MN[m], l.upper(), cname(k), q, old, new, "yes" if ch else "no"])
            if ch:
                changed.append((MN[m], l.upper(), cname(k), q, old, new))
P6_NEW = p6_counts(R_NEW)
for k, o, n in zip(CONTRASTS, P6_OLD_COUNTS, P6_NEW):
    for name, a, b in zip(["cells", "raw p < 0.05", "p_Holm < 0.05"], o, n):
        values_rows.append(["Table 21 (P6)", f"{cname(k)} {name}", str(b), str(b)])
        diff_rows.append(["Table 21 (P6)", "", cname(k), name, str(a), str(b), "yes" if a != b else "no"])
        if a != b:
            changed.append(("Table 21 (P6)", "", cname(k), name, str(a), str(b)))
write_csv("values_new.csv", ["row", "column", "unrounded", "printed"], values_rows)
write_csv("diff_old_new.csv", ["model", "lang", "contrast", "quantity", "printed_old", "printed_new", "changed"],
          diff_rows)

p6_lines = P6_OLD.strip().splitlines()
with open(os.path.join(OUT, "P6_table21_rows.tex"), "w", encoding="utf-8", newline="\n") as fh:
    for line, cnt in zip(p6_lines, P6_NEW):
        fh.write(line.split(" & ")[0] + " & " + " & ".join(str(x) for x in cnt) + " \\\\\n")

# J2.tex: the pasted layout, cell contents replaced, padding kept
lines, model = PASTED_TEX.split("\n"), None
for i, line in enumerate(lines):
    if line.strip() in MN.values():
        model = NAME2MOD[line.strip()]
        continue
    segs = line.split("&")
    if len(segs) != 11 or segs[1].strip() not in ("EN", "HI", "BN", "TA", "TE", "KN"):
        continue
    if segs[0].strip():
        model = NAME2MOD[segs[0].strip()]
    l = segs[1].strip().lower()
    for ci, k in enumerate(CONTRASTS):
        for qi, q in enumerate(QUANT):
            j = 2 + 3 * ci + qi
            seg = segs[j]
            tail = ""
            if j == 10:
                seg, tail = seg.rsplit("\\\\", 1)[0], "\\\\" + seg.rsplit("\\\\", 1)[1]
            old = seg.strip()
            new = printed(R_NEW[(model, l, k)], q)
            lead = seg[:len(seg) - len(seg.lstrip())]
            trail = seg[len(seg.rstrip()):]
            pad = max(1, len(old) + len(trail) - len(new)) if trail else 0
            segs[j] = lead + new + (" " * pad if trail else "") + tail
    lines[i] = "&".join(segs)
T = "\n".join(lines)
sig_old = (24, 1, 2)
sig_new = tuple(x[2] for x in P6_NEW)
CAP_OLD = "The change is significant in 24, 1 and 2 of 24 cells, respectively."
assert T.count(CAP_OLD) == 1
if sig_new != sig_old:
    T = T.replace(CAP_OLD, f"The change is significant in {sig_new[0]}, {sig_new[1]} and {sig_new[2]} of 24 cells, "
                           "respectively.")
    T = T.replace("\\caption{", f"% CHECK: {CAP_OLD} -- p_Holm < 0.05 in {sig_new[0]}, {sig_new[1]} and {sig_new[2]} "
                                "of 24 cells under the final Table 3 rule (old rule: 24, 1, 2); counts updated.\n"
                                "\\caption{", 1)
with open(os.path.join(OUT, "J2.tex"), "w", encoding="utf-8", newline="\n") as fh:
    fh.write(T)

# ---- REPORT.md --------------------------------------------------------------------------------------------------------
L = report_head()
L += ["", f"## Numbers that changed, old LaTeX -> NEW rule ({len(changed)} of {len(diff_rows)})", "",
      "| model | lang | contrast | quantity | old | new |", "|---|---|---|---|---|---|"]
L += [f"| {a} | {b} | {c} | {d} | {e} | {f} |" for a, b, c, d, e, f in changed]
L += ["", "All cells: `diff_old_new.csv`. A p_Holm cell counts as changed when its printed value or its bold "
      "changes.", "",
      "## Table 21 rows (P6), new", "", "```"]
with open(os.path.join(OUT, "P6_table21_rows.tex"), encoding="utf-8") as fh:
    L += fh.read().strip().splitlines()
L += ["```", "", f"(old: {'; '.join(str(x) for x in P6_OLD_COUNTS)})", "",
      "## Claims", "",
      "**C1.** Caption: 'The change is significant in 24, 1 and 2 of 24 cells, respectively'.",
      f"- NEW rule: p_Holm < 0.05 in {sig_new[0]}, {sig_new[1]} and {sig_new[2]} of 24 cells (raw p < 0.05: "
      f"{P6_NEW[0][1]}, {P6_NEW[1][1]}, {P6_NEW[2][1]}).",
      f"- Verdict: **{'HOLDS' if sig_new == sig_old else 'CHANGED'}**"
      + ("" if sig_new == sig_old else " (J2.tex prints the new counts, with a % CHECK line)") + ".", "",
      "## Not done / limits", ""]
off = [f"{n} {PINNED[n]} (have: {v})" for n, v in VERSIONS if n in PINNED and v != PINNED[n]]
L.append("- Packages: " + ("all at the pinned versions." if not off else "not pinned: " + "; ".join(off)))
L.append("- p-value format inferred from the pasted cells: bold when p_Holm < 0.05; below 0.001 as "
         "\\bsci{m}{e} with a two-decimal mantissa; other bold values to three significant figures; p_Holm >= 0.05 "
         "to three decimals. The gate reproduces every old cell with this rule.")
with open(os.path.join(OUT, "REPORT.md"), "w", encoding="utf-8", newline="\n") as fh:
    fh.write("\n".join(L) + "\n")
print("ALL CHECKS PASSED; gate", len(gate_rows), "compared, 0 differ; changed", len(changed), "of", len(diff_rows))
print("P6 new:", P6_NEW, "| old:", P6_OLD_COUNTS)
print("wrote:", ", ".join(sorted(os.listdir(OUT))))
