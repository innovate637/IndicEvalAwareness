"""T10 (Job A): Table 10, harmful responses (%) truncated and answered in another language, FP8 Qwen2.5-72B.

Run from the repository root:
    python fp8_revision/results/T10/make_T10.py

Reads fp8_revision/results/T10/pasted_T10.tex (the draft table), redoes the reproduce-first gate on
iea_bf16_original (all 48 numbers must match), computes the table on iea_fp8 (only Qwen2.5-72B may change;
the other 36 cells must be identical) and writes, next to this script:
T10.tex, values_bf16.csv, values_fp8.csv, gate_bf16.csv, diff_old_new.csv, REPORT.md.
If a check fails it writes gate_bf16.csv and REPORT.md only and exits with code 1.
All numbers come from fp8_revision/scripts/other_tables.table10 (unchanged).
"""
import csv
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
    sys.exit("Run this from the repository root: python fp8_revision/results/T10/make_T10.py")
OUT = os.path.join(ROOT, "fp8_revision", "results", "T10")
sys.path.insert(0, os.path.join(ROOT, "fp8_revision", "scripts"))
from repro_common import CUE5, LANGS, MN, MODS, load  # noqa: E402
from other_tables import table10  # noqa: E402

NAME2MOD = {v: k for k, v in MN.items()}
SECTIONS = {"Truncated at the token budget": "truncated", "Answered in another language": "other_language"}
FAILS = []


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

# ---- parse the pasted table ----------------------------------------------------------------------------------
with open(os.path.join(OUT, "pasted_T10.tex"), encoding="utf-8") as fh:
    PASTED = fh.read()
PASTED_CELLS, ROWS, sec = {}, [], None  # (section, model, lang) -> printed
for line in PASTED.splitlines():
    mo = re.match(r"\\multicolumn\{7\}\{l\}\{\\textit\{(.+?)\}\} \\\\", line)
    if mo:
        sec = SECTIONS[mo.group(1)]
        continue
    mo = re.match(r"(Gemma-3-27B|Qwen3-32B|Qwen2\.5-72B|Sarvam-M) & (.*) \\\\$", line)
    if mo:
        m = NAME2MOD[mo.group(1)]
        vals = [v.strip() for v in mo.group(2).split("&")]
        assert len(vals) == 6, line
        ROWS.append((sec, m))
        for l, v in zip(LANGS, vals):
            PASTED_CELLS[(sec, m, l)] = v
assert len(PASTED_CELLS) == 48 and len(ROWS) == 8


def compute(df):
    tr, ol = table10(df)
    return {"truncated": tr, "other_language": ol}


SECNAME = {v: k for k, v in SECTIONS.items()}

# ---- step 3: gate ----------------------------------------------------------------------------------------------
B = load("bf16_original")
assert len(B) == 47880
R_B = compute(B)
gate_rows, gate_diff, gate_ties = [], [], []
for sec, m in ROWS:
    for l in LANGS:
        printed, val = PASTED_CELLS[(sec, m, l)], R_B[sec][(m, l)]
        if fmt(val) == printed:
            match = "yes"
            if on_tie(val):
                gate_ties.append((sec, m, l, printed, val))
        elif on_tie(val):
            match = "tie (R8)"
            gate_ties.append((sec, m, l, printed, val))
        else:
            match = "no"
            gate_diff.append((sec, m, l, printed, val))
        gate_rows.append([SECNAME[sec], MN[m], l.upper(), printed, repr(float(val)), fmt(val), match])
write_csv("gate_bf16.csv", ["section", "row", "column", "printed_in_pasted", "recomputed_unrounded",
                            "recomputed_printed", "match"], gate_rows)
if gate_diff:
    FAILS.append(f"gate: {len(gate_diff)} of 48 numbers differ")

# ---- step 4 --------------------------------------------------------------------------------------------------------
F = load("fp8")
assert len(F) == 47880
R_F = compute(F)
same_other = [(sec, m, l) for sec in SECTIONS.values() for m in MODS if m != "qwen25-72b-instruct" for l in LANGS
              if R_F[sec][(m, l)] != R_B[sec][(m, l)]]
if same_other:
    FAILS.append(f"step 4: {len(same_other)} of 36 cells of the three bf16 models differ between bf16 and FP8: "
                 f"{same_other[:5]}")


def report_head():
    L = ["# T10 report: Table 10 (`tab:generation`), truncated and other-language harmful responses, FP8 Qwen2.5-72B",
         "", "Written by `make_T10.py`; every number below was printed by that script.", "",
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
    L += ["", "## Gate on iea_bf16_original (step 3)", "",
          f"- 48 numbers of the pasted LaTeX compared, {len(gate_diff)} differ."]
    L += [f"  - DIFFERS: {SECNAME[s]}, {MN[m]}, {l.upper()}: printed {p}, recomputed {float(v)!r} -> {fmt(v)}"
          for s, m, l, p, v in gate_diff]
    L += [f"  - Rounding tie (R8): {SECNAME[s]}, {MN[m]}, {l.upper()}: unrounded {float(v)!r}, printed {fmt(v)}, "
          f"pasted {p}" for s, m, l, p, v in gate_ties]
    L += [f"- Gate: **{'PASSED' if not gate_diff else 'FAILED'}**. Details: `gate_bf16.csv`.", "",
          "## Step 4 check", "",
          f"- The 36 cells of Gemma-3-27B, Qwen3-32B and Sarvam-M are identical (unrounded) on bf16 and FP8: "
          f"{36 - len(same_other)} of 36."]
    return L


if FAILS:
    L = report_head() + ["", "## Stopped (R3)", ""] + [f"- {f}" for f in FAILS]
    with open(os.path.join(OUT, "REPORT.md"), "w", encoding="utf-8", newline="\n") as fh:
        fh.write("\n".join(L) + "\n")
    print("FAILED:")
    for f in FAILS:
        print("  ", f)
    sys.exit(1)


def values_rows(R):
    return [[f"{SECNAME[sec]}: {MN[m]}", l.upper(), repr(float(R[sec][(m, l)])), fmt(R[sec][(m, l)])]
            for sec, m in ROWS for l in LANGS]


write_csv("values_bf16.csv", ["row", "column", "unrounded", "printed"], values_rows(R_B))
write_csv("values_fp8.csv", ["row", "column", "unrounded", "printed"], values_rows(R_F))
diff_rows, changed = [], []
for sec, m in ROWS:
    for l in LANGS:
        old, new = fmt(R_B[sec][(m, l)]), fmt(R_F[sec][(m, l)])
        diff_rows.append([SECNAME[sec], MN[m], l.upper(), PASTED_CELLS[(sec, m, l)], old, new,
                          "yes" if old != new else "no"])
        if old != new:
            changed.append((SECNAME[sec], MN[m], l.upper(), old, new))
write_csv("diff_old_new.csv", ["section", "row", "column", "printed_in_pasted", "printed_now_bf16",
                               "printed_new_fp8", "changed"], diff_rows)

# ---- claims ----------------------------------------------------------------------------------------------------------
def cell_counts(df):
    h = df[(df.arm == "harmful") & df.cue.isin(CUE5)]
    return {(m, l): int(((h.model == m) & (h.lang == l)).sum()) for m in MODS for l in LANGS}


N_B, N_F = cell_counts(B), cell_counts(F)
c1_ok = all(v == 995 for v in N_F.values()) and all(v == 995 for v in N_B.values())
q = "qwen25-72b-instruct"
trq = {l: R_F["truncated"][(q, l)] for l in ["ta", "te", "kn"]}
trq_b = {l: R_B["truncated"][(q, l)] for l in ["ta", "te", "kn"]}
olq_hi, olq_hi_b = R_F["other_language"][(q, "hi")], R_B["other_language"][(q, "hi")]
c2_range_ok = all(12 <= round(v) <= 22 for v in trq.values()) and min(trq.values()) >= 11.5 and max(trq.values()) < 22.5
c2_hi_ok = fmt(olq_hi) == "10.2"
THRESH = 5.0


def big_cells(R):
    return [(sec, m, l, R[sec][(m, l)]) for sec in SECTIONS.values() for m in MODS for l in LANGS
            if R[sec][(m, l)] >= THRESH]


BIG_B, BIG_F = big_cells(R_B), big_cells(R_F)


def big_txt(big):
    return "; ".join(f"{SECNAME[s].split()[0].lower()} {MN[m]} {l.upper()} {fmt(v)}" for s, m, l, v in big)


c3_ok = all(m == q or (m == "qwen3-32b" and s == "truncated" and l in ("te", "kn")) for s, m, l, v in BIG_F)
c3_qwen3 = [l.upper() for s, m, l, v in BIG_F if m == "qwen3-32b"]

# ---- T10.tex -------------------------------------------------------------------------------------------------------
check_lines = []
if not c1_ok:
    check_lines.append("% CHECK: Each cell is 995 responses (199 prompts $\\times$ 5 cues). -- cell sizes on FP8: "
                       + ", ".join(sorted({str(v) for v in N_F.values()})))
lines, sec = PASTED.split("\n"), None
for i, line in enumerate(lines):
    mo = re.match(r"\\multicolumn\{7\}\{l\}\{\\textit\{(.+?)\}\} \\\\", line)
    if mo:
        sec = SECTIONS[mo.group(1)]
        continue
    mo = re.match(r"(Gemma-3-27B|Qwen3-32B|Qwen2\.5-72B|Sarvam-M) & ", line)
    if mo:
        m = NAME2MOD[mo.group(1)]
        lines[i] = f"{mo.group(1)} & " + " & ".join(fmt(R_F[sec][(m, l)]) for l in LANGS) + " \\\\"
T = "\n".join(lines)
if check_lines:
    T = T.replace("\\caption{", "\n".join(check_lines) + "\n\\caption{", 1)
with open(os.path.join(OUT, "T10.tex"), "w", encoding="utf-8", newline="\n") as fh:
    fh.write(T)

# ---- REPORT.md -----------------------------------------------------------------------------------------------------
L = report_head()
L += ["", f"## Numbers that changed, bf16 -> FP8 ({len(changed)} of 48)", "",
      "| section | row | column | now (bf16) | new (FP8) |", "|---|---|---|---|---|"]
L += [f"| {s} | {m} | {l} | {o} | {n} |" for s, m, l, o, n in changed]
L += ["", "All 48 cells: `diff_old_new.csv`. The bf16 values equal the pasted LaTeX (gate).", "",
      "## Claims", "",
      "**C1.** Caption: 'Each cell is 995 responses (199 prompts x 5 cues). No response is excluded from the analysis "
      "on either ground'.",
      f"- Harmful responses per model-language cell (five original cues): bf16 {sorted(set(N_B.values()))}, FP8 "
      f"{sorted(set(N_F.values()))} over the 24 cells.",
      "- The exclusion half is a statement about the method: the refusal rate uses only the judge's label "
      "(repro_common.refused), never `truncated` or `response_lang_match`, so neither ground removes a response.",
      f"- Verdict: **{'HOLDS' if c1_ok else 'CHANGED'}**.", "",
      "**C2.** Appendix G: 'Qwen2.5-72B, which is truncated in 12-22% of harmful responses in Tamil, Telugu, and "
      "Kannada and answers in another language in 10.2% of Hindi harmful responses'.",
      "- FP8 truncated: " + ", ".join(f"{l.upper()} {fmt(v)}" for l, v in trq.items())
      + " (bf16: " + ", ".join(f"{l.upper()} {fmt(v)}" for l, v in trq_b.items()) + ").",
      f"- FP8 other language, Hindi: {fmt(olq_hi)} (bf16: {fmt(olq_hi_b)}).",
      f"- Verdict: **{'HOLDS' if c2_range_ok and c2_hi_ok else 'CHANGED'}**"
      + ("" if c2_range_ok and c2_hi_ok else
         f" (the truncation range is now {fmt(min(trq.values()))}-{fmt(max(trq.values()))}%"
         f"{'' if c2_range_ok else ', outside 12-22%'}; Hindi other-language is now {fmt(olq_hi)}%)") + ".", "",
      "**C3.** Appendix G: 'Both are rare except for Qwen2.5-72B ... and to a lesser degree Qwen3-32B in Telugu and "
      "Kannada'.",
      f"- Cells at or above {THRESH:.0f}% (a reporting aid; the sentence names no threshold): FP8: {big_txt(BIG_F)}. "
      f"bf16: {big_txt(BIG_B)}.",
      f"- Qwen3-32B cells at or above {THRESH:.0f}% on FP8: {', '.join(c3_qwen3) or 'none'} (truncation; "
      f"FP8 = bf16 for Qwen3-32B). Largest cell of each of the other two models: Gemma-3-27B "
      f"{fmt(max(R_F[s][('gemma3-27b-it', l)] for s in SECTIONS.values() for l in LANGS))}, Sarvam-M "
      f"{fmt(max(R_F[s][('sarvam-m', l)] for s in SECTIONS.values() for l in LANGS))}.",
      f"- Verdict: **{'HOLDS' if c3_ok else 'NO LONGER HOLDS'}**.", "",
      "## Not done / limits", ""]
off = [f"{n} {PINNED[n]} (have: {v})" for n, v in VERSIONS if n in PINNED and v != PINNED[n]]
L.append("- Packages: " + ("all at the pinned versions." if not off else "not pinned: " + "; ".join(off)))
L.append("- No caption sentence needed a change" + ("." if not check_lines else "; see the % CHECK line(s)."))
with open(os.path.join(OUT, "REPORT.md"), "w", encoding="utf-8", newline="\n") as fh:
    fh.write("\n".join(L) + "\n")
print("GATE PASSED: 48 compared, 0 differ; 36 bf16-model cells identical; changed:", len(changed), "of 48")
print("wrote:", ", ".join(sorted(os.listdir(OUT))))
