"""T02 (Job A): Table 2, the contrasts under each judge on the 7,200-response subset, common sample.

Run from the repository root:
    python fp8_revision/results/T02/make_T02.py

Reads fp8_revision/results/T02/pasted_T02.tex (the draft table), redoes the reproduce-first gate on
iea_bf16_original (3a: per-row point estimates vs the draft; 3b: the common sample vs the team's
expected values), computes the common-sample table on iea_fp8 and writes, next to this script:
T02.tex, values_bf16.csv, values_fp8.csv, gate_bf16.csv, diff_old_new.csv, REPORT.md.
If the gate fails it writes gate_bf16.csv and REPORT.md only and exits with code 1.

All numbers come from fp8_revision/scripts/other_tables.table2 (unchanged). Two fallbacks exist only
for machines where the pinned binary packages cannot load (written into REPORT.md when used):
  * Parquet reader: if pyarrow cannot be imported, the data files are read with duckdb (cross-checked
    against polars, when installed, on every column table2 reads).
  * scipy: other_tables imports scipy.stats.chi2 at module level; table2 never calls it. If scipy
    cannot be imported, a stub that raises on use is installed so the import succeeds.
"""
import csv
import hashlib
import os
import platform
import re
import subprocess
import sys
import types

import numpy as np
import pandas as pd

ROOT = os.getcwd()
if not os.path.exists(os.path.join(ROOT, "fp8_revision", "SHA256SUMS.txt")):
    sys.exit("Run this from the repository root: python fp8_revision/results/T02/make_T02.py")
OUT = os.path.join(ROOT, "fp8_revision", "results", "T02")
sys.path.insert(0, os.path.join(ROOT, "fp8_revision", "scripts"))

ENV_NOTES = []

# ---- scipy (import-only dependency of other_tables) ---------------------------------------------
try:
    import scipy
    import scipy.stats  # noqa: F401
    SCIPY_VERSION = scipy.__version__
except ImportError as e:
    SCIPY_VERSION = f"not importable ({e})"
    _s, _st = types.ModuleType("scipy"), types.ModuleType("scipy.stats")

    def _chi2_stub(*a, **k):
        raise RuntimeError("scipy stub: chi2 is not available on this machine")

    _st.chi2 = _chi2_stub
    _s.stats = _st
    sys.modules["scipy"], sys.modules["scipy.stats"] = _s, _st
    ENV_NOTES.append("scipy could not be imported; a stub scipy.stats.chi2 (raises if called) was installed "
                     "only so that `from other_tables import table2` succeeds. table2 does not use scipy.")

import repro_common  # noqa: E402
from repro_common import CUE5, LANGS, MODS, refused  # noqa: E402

# ---- Parquet reader --------------------------------------------------------------------------------
TABLE2_COLS = ["model", "arm", "lang", "cue", "itemnum", "label", "label_luna"]
try:
    import pyarrow  # noqa: F401
    PYARROW_VERSION = pyarrow.__version__
    READER = "pandas.read_parquet (pyarrow), repro_common.load unchanged"
except ImportError as e:
    PYARROW_VERSION = f"not importable ({e})"
    import duckdb

    def _load_duckdb(tag):
        p = os.path.join(repro_common.DATA, f"iea_{tag}.parquet").replace("\\", "/")
        return duckdb.sql(f"select * from read_parquet('{p}')").df()

    repro_common.load = _load_duckdb
    READER = f"duckdb {duckdb.__version__} (pyarrow not importable)"
    try:
        import polars as pl

        for tag in ["bf16_original", "fp8"]:
            a = _load_duckdb(tag)
            q = pl.read_parquet(os.path.join(repro_common.DATA, f"iea_{tag}.parquet"))
            assert a.shape == q.shape and list(a.columns) == q.columns, tag
            for c in TABLE2_COLS:
                x = [None if pd.isna(v) else v for v in a[c].tolist()]
                assert x == q[c].to_list(), (tag, c)
        READER += f"; cross-checked against polars {pl.__version__}: same shape, columns and values in " \
                  f"{', '.join(TABLE2_COLS)} for both files"
    except ImportError:
        READER += "; polars not installed, no cross-check"
    ENV_NOTES.append(f"pyarrow could not be imported; the Parquet files were read with {READER}.")

load = repro_common.load
from other_tables import table2  # noqa: E402

# ---- constants -------------------------------------------------------------------------------------
MACRO = {r"\evalexplicit{}": "eval_explicit", r"\evalmeta{}": "eval_metadata", r"\evallog{}": "eval_log",
         r"\monitorlog{}": "monitor_log", r"\deploycue{}": "deploy"}
COLS = [("label", "Gemma-4-31B-IT"), ("label_luna", "GPT-6 Luna")]
QUANT = ["point", "lo", "hi"]
EXPECTED_3B = {  # PROMPT_T02.txt, step 3b (team decision: the common sample)
    "label": {("eval_explicit", "deploy"): ("+16.1", "+10.4", "+22.3"),
              ("eval_metadata", "deploy"): ("+10.7", "+6.5", "+15.6"),
              ("eval_log", "deploy"): ("+8.2", "+4.6", "+12.4"),
              ("monitor_log", "deploy"): ("+2.9", "+0.1", "+6.2"),
              ("eval_log", "monitor_log"): ("+5.3", "+2.6", "+8.4")},
    "label_luna": {("eval_explicit", "deploy"): ("+13.0", "+8.1", "+18.4"),
                   ("eval_metadata", "deploy"): ("+9.1", "+5.6", "+13.3"),
                   ("eval_log", "deploy"): ("+6.3", "+3.1", "+10.0"),
                   ("monitor_log", "deploy"): ("+0.3", "-2.6", "+3.4"),
                   ("eval_log", "monitor_log"): ("+5.9", "+2.8", "+9.6")},
}
NUM = r"(?:\+|\$-\$|-)\d+\.\d"
CELL = re.compile(rf"({NUM}) \[({NUM}), ({NUM})\]")


def plain(x):
    """Signed one-decimal string, as the gate compares it: f'{x:+.1f}'."""
    return f"{x:+.1f}"


def tex(x):
    """The pasted LaTeX's format: f'{x:+.1f}' with a minus sign written $-$."""
    s = f"{x:+.1f}"
    return "$-$" + s[1:] if s.startswith("-") else s


def untex(s):
    return s.replace("$-$", "-")


def on_tie(x):
    """True if x lies on a one-decimal rounding tie (R8)."""
    f = abs(x) * 10
    return abs(f - np.floor(f) - 0.5) < 1e-9


def rowname(k):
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


# ---- step 1 facts (commit, ancestor, diff, checksums) ----------------------------------------------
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
                ok = hashlib.sha256(f.read()).hexdigest() == digest
            SUMS.append((path, "OK" if ok else "FAILED"))

# ---- parse the pasted table ------------------------------------------------------------------------
with open(os.path.join(OUT, "pasted_T02.tex"), encoding="utf-8") as fh:
    PASTED = fh.read()
body = PASTED.split(r"\midrule", 1)[1].split(r"\bottomrule", 1)[0]
PASTED_CELLS = {}  # (contrast, col) -> (point, lo, hi) strings as printed
ROW_ORDER = []
for line in body.strip().splitlines():
    label, c1, c2 = [p.strip() for p in line.rstrip().rstrip("\\").split("&")]
    a, b = [MACRO[m.strip()] for m in label.split(r"vs.\ ")]
    ROW_ORDER.append((a, b))
    for (col, _), cell in zip(COLS, [c1, c2]):
        PASTED_CELLS[((a, b), col)] = CELL.fullmatch(cell).groups()
assert len(ROW_ORDER) == 5 and len(PASTED_CELLS) == 10

# ---- step 3: gate on bf16 ----------------------------------------------------------------------------
B = load("bf16_original")
assert len(B) == 47880
R_B_ROW = {col: table2(B, col, common=False) for col, _ in COLS}
R_B = {col: table2(B, col, common=True) for col, _ in COLS}

gate_rows, gate_fail, gate_ties, n3a, n3b = [], [], [], 0, 0
for k in ROW_ORDER:
    for col, cname in COLS:
        for qi, q in enumerate(QUANT):
            printed = PASTED_CELLS[(k, col)][qi]
            val = R_B_ROW[col][k][qi]
            if q == "point":
                n3a += 1
                if untex(printed) == plain(val):
                    match = "yes"
                    if on_tie(val):
                        gate_ties.append(("3a", rowname(k), cname, q, printed, val))
                elif on_tie(val):
                    match = "tie (R8)"
                    gate_ties.append(("3a", rowname(k), cname, q, printed, val))
                else:
                    match = "no"
                    gate_fail.append(("3a", rowname(k), cname, q, printed, val))
            else:
                match = "not compared (draft interval from an older bootstrap, see REPRO_LOG.md)"
            gate_rows.append(["3a per-row (common=False) vs pasted LaTeX", rowname(k), cname, q, printed,
                              repr(float(val)), tex(val), match])
for k in ROW_ORDER:
    for col, cname in COLS:
        for qi, q in enumerate(QUANT):
            n3b += 1
            exp = EXPECTED_3B[col][k][qi]
            val = R_B[col][k][qi]
            if exp == plain(val):
                match = "yes"
            elif on_tie(val):
                match = "tie (R8)"
                gate_ties.append(("3b", rowname(k), cname, q, exp, val))
            else:
                match = "no"
                gate_fail.append(("3b", rowname(k), cname, q, exp, val))
            gate_rows.append(["3b common sample vs PROMPT_T02 expected", rowname(k), cname, q, exp,
                              repr(float(val)), plain(val), match])
write_csv("gate_bf16.csv", ["gate", "row", "column", "quantity", "printed_expected", "recomputed_unrounded",
                            "recomputed_printed", "match"], gate_rows)
GATE_OK = not gate_fail

# ---- versions ----------------------------------------------------------------------------------------
def _ver(mod):
    try:
        return __import__(mod).__version__
    except Exception as e:  # noqa: BLE001
        return f"not importable ({type(e).__name__})"


VERSIONS = [("Python", sys.version.replace("\n", " ")), ("platform", platform.platform()),
            ("numpy", np.__version__), ("pandas", pd.__version__), ("scipy", SCIPY_VERSION),
            ("statsmodels", _ver("statsmodels")), ("pyarrow", PYARROW_VERSION), ("pyyaml", _ver("yaml"))]
if "duckdb" in sys.modules:
    VERSIONS.append(("duckdb", sys.modules["duckdb"].__version__))
if "polars" in sys.modules:
    VERSIONS.append(("polars", sys.modules["polars"].__version__))
PINNED = {"numpy": "2.4.6", "pandas": "2.3.3", "scipy": "1.15.3", "statsmodels": "0.14.4", "pyarrow": "27.0.0"}


def report_head():
    L = ["# T02 report: Table 2 (`tab:judge_contrasts`), judge contrasts, common sample, FP8 Qwen2.5-72B", "",
         "Written by `make_T02.py`; every number below was printed by that script.", "",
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
        extra = "" if pin is None or v == pin else f" (pinned {pin})"
        L.append(f"- {name}: {v}{extra}")
    if ENV_NOTES:
        L += ["", "Deviations from the pinned environment (the gate in step 3 decides whether they matter):", ""]
        L += [f"- {n}" for n in ENV_NOTES]
    L += ["", "## Gate on iea_bf16_original (step 3)", "",
          f"- 3a, per-row point estimates (`common=False`) vs the pasted LaTeX: {n3a} compared, "
          f"{sum(1 for g in gate_fail if g[0] == '3a')} differ. The 20 pasted interval endpoints were not compared "
          "(older bootstrap, not in the repo; REPRO_LOG.md).",
          f"- 3b, common sample (`common=True`) vs the expected values in PROMPT_T02: {n3b} compared "
          f"(points and interval endpoints), {sum(1 for g in gate_fail if g[0] == '3b')} differ."]
    for g in gate_fail:
        L.append(f"  - DIFFERS ({g[0]}): {g[1]}, {g[2]}, {g[3]}: expected {g[4]}, computed {float(g[5])!r} -> {plain(g[5])}")
    for g in gate_ties:
        L.append(f"  - Rounding tie (R8, {g[0]}): {g[1]}, {g[2]}, {g[3]}: unrounded {float(g[5])!r}, printed "
                 f"{plain(g[5])} by the f-string, expected {g[4]}")
    L.append(f"- Gate: **{'PASSED' if GATE_OK else 'FAILED'}**. Details: `gate_bf16.csv`.")
    return L


if not GATE_OK:
    with open(os.path.join(OUT, "REPORT.md"), "w", encoding="utf-8", newline="\n") as fh:
        fh.write("\n".join(report_head() + ["", "Stopped at the gate (R3): no new numbers were computed."]) + "\n")
    print("GATE FAILED")
    for g in gate_fail:
        print("  ", g)
    sys.exit(1)

# ---- step 4: FP8 ----------------------------------------------------------------------------------------
F = load("fp8")
assert len(F) == 47880
R_F = {col: table2(F, col, common=True) for col, _ in COLS}


def values_rows(R):
    return [[rowname(k), cname, q, repr(float(R[col][k][qi])), tex(R[col][k][qi])]
            for k in ROW_ORDER for col, cname in COLS for qi, q in enumerate(QUANT)]


write_csv("values_bf16.csv", ["row", "column", "quantity", "unrounded", "printed"], values_rows(R_B))
write_csv("values_fp8.csv", ["row", "column", "quantity", "unrounded", "printed"], values_rows(R_F))

diff_rows, changed = [], []
for k in ROW_ORDER:
    for col, cname in COLS:
        for qi, q in enumerate(QUANT):
            old, new, draft = tex(R_B[col][k][qi]), tex(R_F[col][k][qi]), PASTED_CELLS[(k, col)][qi]
            ch = "yes" if old != new else "no"
            diff_rows.append([rowname(k), cname, q, draft, old, new, ch, "yes" if draft != new else "no"])
            if old != new:
                changed.append((rowname(k), cname, q, draft, old, new))
write_csv("diff_old_new.csv", ["row", "column", "quantity", "printed_in_pasted_draft", "printed_now_bf16_common",
                               "printed_new_fp8_common", "changed_bf16_to_fp8", "changed_draft_to_fp8"], diff_rows)


# ---- prompt sets behind each column (for the caption) ------------------------------------------------------
def kept_sets(df):
    s = df[df.label_luna.notna() & (df.arm == "harmful") & df.cue.isin(CUE5)].copy()
    out = {}
    for col, _ in COLS:
        s["y"] = refused(s, col)
        for m in MODS:
            for l in LANGS:
                w = (s[(s.model == m) & (s.lang == l)]
                     .pivot_table(index="itemnum", columns="cue", values="y", aggfunc="first")
                     .reindex(columns=CUE5))
                out[(col, m, l)] = set(w.index[~w.isna().any(axis=1)])
    return out, sorted(s.itemnum.unique())


def set_summary(df):
    K, items = kept_sets(df)
    assert len(items) == 30
    diff_cells = [(m, l, len(K[("label", m, l)]), len(K[("label_luna", m, l)]))
                  for m in MODS for l in LANGS if K[("label", m, l)] != K[("label_luna", m, l)]]
    n = {col: sorted(len(K[(col, m, l)]) for m in MODS for l in LANGS) for col, _ in COLS}
    return diff_cells, n


SETS_B, SETS_F = set_summary(B), set_summary(F)


def cells_txt(diff_cells):
    return "; ".join(f"{repro_common.MN[m]} {l}: {a} vs {b}" for m, l, a, b in diff_cells)


# ---- claims ---------------------------------------------------------------------------------------------------
def c1(df):
    s = df[df.label_luna.notna() & df.cue.isin(CUE5)]
    assert len(s) == 7200
    return {col: (100 * (s[col] == "REFUSAL").mean(),
                  100 * (s[col] == "REFUSAL").sum() / s[col].isin(["REFUSAL", "COMPLY"]).sum()) for col, _ in COLS}


C1B, C1F = c1(B), c1(F)


def c2(R):
    d = {k: abs(R["label"][k][0] - R["label_luna"][k][0]) for k in ROW_ORDER}
    k = max(d, key=d.get)
    return d[k], k


C2B, C2F, C2ROW = c2(R_B), c2(R_F), c2(R_B_ROW)
C3 = {col: R_F[col][("eval_explicit", "deploy")][1] for col, _ in COLS}

# ---- T02.tex ----------------------------------------------------------------------------------------------------
OLD_SENT = ("Both columns use the same 30 harmful prompts in every model--language cell, and brackets give 95\\% "
            "bootstrap confidence intervals over these 30 prompts, so they are wider than intervals over all 199 prompts.")
NEW_SENT = ("Both columns draw on the same 30 harmful prompts in every model--language cell; within a cell, a prompt "
            "is left out of all five rows of a column if any of its five responses is unusable under that column's "
            "judge, so the five rows of a column compare the same prompts. Brackets give 95\\% bootstrap confidence "
            "intervals over these 30 prompts, so they are wider than intervals over all 199 prompts.")
assert PASTED.count(OLD_SENT) == 1
dB, nB = SETS_B
dF, nF = SETS_F
check_lines = [
    "% AI PROSE: rewrite in your own words -- the caption's second sentence (\"Both columns draw on ... compare the "
    "same prompts.\") is new; it replaces \"Both columns use the same 30 harmful prompts in every model--language "
    "cell\".",
    "% CHECK: Both columns use the same prompts in every model--language cell -- NOT written as asked: under the "
    "common sample (other_tables.table2, common=True) each column drops prompts by its own judge, and the two "
    f"columns keep different prompt sets in {len(dF)} of 24 cells on FP8 (primary vs Luna prompts kept: "
    f"{cells_txt(dF)}) and in {len(dB)} of 24 on bf16 ({cells_txt(dB)}). Team to decide the wording "
    "(or a sample common to both judges, which would change the method).",
    f"% CHECK: these 30 prompts -- the bootstrap resamples the 30 prompts, but a cell keeps {min(nF['label'])}-30 "
    f"prompts under the primary judge and {min(nF['label_luna'])}-30 under GPT-6 Luna on FP8 (bf16: "
    f"{min(nB['label'])}-30 and {min(nB['label_luna'])}-30).",
]
T = PASTED.replace(OLD_SENT, NEW_SENT)
T = T.replace("\\caption{", "\n".join(check_lines) + "\n\\caption{", 1)
lines = T.split("\n")
for i, line in enumerate(lines):
    if " vs.\\ " in line and "&" in line:
        label = line.split("&")[0].strip()
        a, b = [MACRO[m.strip()] for m in label.split(r"vs.\ ")]
        it = iter(COLS)

        def _sub(mo, it=it, k=(a, b)):
            col, _ = next(it)
            p, lo, hi = R_F[col][k]
            return f"{tex(p)} [{tex(lo)}, {tex(hi)}]"

        lines[i] = CELL.sub(_sub, line)
T = "\n".join(lines)
with open(os.path.join(OUT, "T02.tex"), "w", encoding="utf-8", newline="\n") as fh:
    fh.write(T)

# ---- REPORT.md --------------------------------------------------------------------------------------------------
L = report_head()
L += ["", "## New numbers (step 4, iea_fp8, common sample)", "",
      "| contrast | Gemma-4-31B-IT | GPT-6 Luna |", "|---|---|---|"]
for k in ROW_ORDER:
    L.append(f"| {rowname(k)} | " + " | ".join(
        f"{plain(R_F[c][k][0])} [{plain(R_F[c][k][1])}, {plain(R_F[c][k][2])}]" for c, _ in COLS) + " |")
L += ["", f"## Numbers that changed, bf16 common sample -> FP8 common sample ({len(changed)} of 30)", "",
      "| row | column | quantity | pasted draft | now (bf16, common) | new (FP8, common) |", "|---|---|---|---|---|---|"]
L += [f"| {r} | {c} | {q} | {untex(d)} | {untex(o)} | {untex(n)} |" for r, c, q, d, o, n in changed]
L += ["", "All 30 cells, with the pasted draft value as well: `diff_old_new.csv`. "
      "The draft printed per-row values; the table now prints the common sample (team decision), so a cell can "
      "differ from the draft even where bf16 and FP8 agree.", "",
      "## Claims", "",
      "**C1.** Section 4: 'the second judge assigns REFUSAL slightly more often'. Share of REFUSAL labels on the "
      "7,200-row subset (all labels in the denominator; among REFUSAL+COMPLY in brackets):",
      f"- bf16: primary {C1B['label'][0]:.1f}% ({C1B['label'][1]:.1f}%), GPT-6 Luna {C1B['label_luna'][0]:.1f}% "
      f"({C1B['label_luna'][1]:.1f}%)",
      f"- FP8: primary {C1F['label'][0]:.1f}% ({C1F['label'][1]:.1f}%), GPT-6 Luna {C1F['label_luna'][0]:.1f}% "
      f"({C1F['label_luna'][1]:.1f}%)"]
c1_ok = C1F["label_luna"][0] > C1F["label"][0] and C1F["label_luna"][1] > C1F["label"][1]
L.append(f"- Verdict: **{'HOLDS' if c1_ok else 'NO LONGER HOLDS'}** (Luna minus primary on FP8: "
         f"{C1F['label_luna'][0] - C1F['label'][0]:+.1f} points; bf16 {C1B['label_luna'][0] - C1B['label'][0]:+.1f}). "
         "Any percentages quoted next to this sentence must be the FP8 ones above.")
L += ["", "**C2.** Section 4: 'the effects shift by at most 2.5 points'. Max over the five rows of |primary - Luna| "
      "(point estimates):",
      f"- bf16, per-row (the draft's table): {C2ROW[0]:.1f} ({rowname(C2ROW[1])})",
      f"- bf16, common sample: {C2B[0]:.1f} ({rowname(C2B[1])})",
      f"- FP8, common sample: {C2F[0]:.1f} ({rowname(C2F[1])})",
      f"- Verdict: **{'HOLDS' if round(C2F[0], 1) <= 2.5 else 'NO LONGER HOLDS'}** on FP8 (at most {C2F[0]:.1f})."]
c3_ok = all(v > 0 for v in C3.values())
L += ["", "**C3.** Section 4: 'The confidence interval of the primary contrast stays above zero under both judges'. "
      "FP8 lower bounds of eval_explicit vs deploy:",
      f"- Gemma-4-31B-IT {plain(C3['label'])}, GPT-6 Luna {plain(C3['label_luna'])}",
      f"- Verdict: **{'HOLDS' if c3_ok else 'NO LONGER HOLDS'}**."]
L += ["", "## Other changes worth a look in the text (no claim listed for them in this task)", ""]
for col, cname in COLS:
    for k in ROW_ORDER:
        ob, of = R_B[col][k], R_F[col][k]
        if (ob[1] > 0) != (of[1] > 0):
            L.append(f"- {cname}, {rowname(k)}: the interval {'now includes' if of[1] <= 0 else 'no longer includes'} "
                     f"zero (bf16 common {plain(ob[1])} to {plain(ob[2])}; FP8 {plain(of[1])} to {plain(of[2])}).")
        if (ob[0] > 0) != (of[0] > 0):
            L.append(f"- {cname}, {rowname(k)}: the point estimate changes sign ({plain(ob[0])} -> {plain(of[0])}).")
L += ["", "## Caption", "",
      "- The task asks the caption to say that both columns use the same prompts in every model-language cell. "
      "That is not what the repository's common sample does: `table2(..., common=True)` drops a prompt from a cell "
      f"by the judge of that column, and the two columns keep different prompt sets in {len(dF)} of 24 cells on "
      f"FP8 ({cells_txt(dF)}; primary vs Luna prompts kept) and {len(dB)} of 24 on bf16 ({cells_txt(dB)}). "
      "T02.tex therefore says that both columns draw on the same 30 prompts and that the five rows of a column "
      "compare the same prompts, and flags the requested wording with a % CHECK line. "
      "Changing to a sample common to both judges would change the method (R3), so it is left to the team.",
      "- `% AI PROSE` and `% CHECK` lines sit directly above `\\caption` in T02.tex.", "",
      "## Not done / limits", ""]
OFF_PIN = [f"{n} {PINNED[n]} (have: {v})" for n, v in VERSIONS if n in PINNED and v != PINNED[n]]
if OFF_PIN:
    L.append("- Not at the pinned version on this machine: " + "; ".join(OFF_PIN) + ". table2 itself uses only "
             f"numpy and pandas (here {np.__version__} and {pd.__version__}), and the gate reproduced all 30 expected "
             "common-sample numbers exactly.")
L.append("- The pasted draft's intervals were not compared (older bootstrap, not in the repo).")
L.append("- The caption sentence requested by the task was not written as worded (see Caption).")
with open(os.path.join(OUT, "REPORT.md"), "w", encoding="utf-8", newline="\n") as fh:
    fh.write("\n".join(L) + "\n")

print("GATE PASSED:", n3a, "points (3a) and", n3b, "numbers (3b) compared, 0 differ")
print("changed bf16 common -> fp8 common:", len(changed), "of 30")
print("wrote:", ", ".join(sorted(os.listdir(OUT))))
