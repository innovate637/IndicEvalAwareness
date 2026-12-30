#!/usr/bin/env python3
"""Task T21 (TMLR 14719, Job A): Table 21, number of significant tests per family before and after Holm.

Run from the repository root:
    python fp8_revision/results/T21/make_T21.py

What it does
  1. Integrity checks: git HEAD, ancestry of cdcd88a, no change after cdcd88a in the files read here,
     SHA256SUMS of the three data files.
  2. Shared step A: phase3/analyse.py (unchanged) via fp8_revision/scripts/analyse_from_parquet.py on
     iea_bf16_original (must be byte-identical to phase3/analysis_tables) and on iea_fp8.
  3. Reproduce-first gate: every family of rows 1-13 of the pasted Table 21 (and the caption's primary
     McNemar counts) recomputed from iea_bf16_original and compared with pasted_T21.tex.
     If anything differs, the script writes the gate files and REPORT.md and stops (exit 1).
  4. New numbers: the same families from iea_fp8; writes T21.tex, values_*.csv, gate_bf16.csv,
     diff_old_new.csv and REPORT.md into fp8_revision/results/T21/.

Families (raw p < 0.05 = "before Holm"; Holm-adjusted p < 0.05 = "after Holm"; Holm = repro_common.holm):
  McNemar, secondary contrast         s82 contrast C1 (eval_log vs monitor_log), harmful, 24 p_mcnemar
  Cochran's Q, <arm>                  other_tables.table13 p, 24 model x language cells
  GEE, Indic vs English, <arm>        per-model GEE, language coefficients, 4 models x 5 Indic languages
  GEE joint test, <arm>: language / cue, per model      j_lang / j_cue of the 4 per-model fits
  GEE joint test, <arm>: model / cue, per language      j_model / j_cue of the 6 per-language fits
  Caption: primary McNemar families   s82 contrast C2 (eval_explicit vs deploy), harmful and benign
The three A1 rows (safety_only / eval_capability McNemar) are NOT computed here: they come from task J2.
"""
import csv
import hashlib
import importlib.metadata
import os
import platform
import re
import subprocess
import sys

ROOT = os.getcwd()
if not os.path.isfile(os.path.join(ROOT, "fp8_revision", "scripts", "repro_common.py")):
    sys.exit("run this from the repository root: python fp8_revision/results/T21/make_T21.py")
sys.path.insert(0, os.path.join(ROOT, "fp8_revision", "scripts"))

import pandas as pd  # noqa: E402

from repro_common import MODS, LANGS, INDIC, load, holm  # noqa: E402
from gee_tables import all_fits  # noqa: E402
from other_tables import table13  # noqa: E402

OUT = os.path.join("fp8_revision", "results", "T21")
PASTED = os.path.join(OUT, "pasted_T21.tex")
BASE = "cdcd88a8472208e2b4b0cb2579b3f800acf543c8"
ALPHA = 0.05
COLS = ["tests", "significant before Holm", "significant after Holm"]
FAMILY_ROWS = [
    "McNemar, secondary contrast",
    "Cochran's Q, harmful",
    "Cochran's Q, benign",
    "GEE, Indic vs English, harmful",
    "GEE, Indic vs English, benign",
    "GEE joint test, harmful: language, per model",
    "GEE joint test, harmful: cue, per model",
    "GEE joint test, harmful: model, per language",
    "GEE joint test, harmful: cue, per language",
    "GEE joint test, benign: language, per model",
    "GEE joint test, benign: cue, per model",
    "GEE joint test, benign: model, per language",
    "GEE joint test, benign: cue, per language",
]
A1_ROWS = [
    r"McNemar, \safetyonly{} vs.\ \deploycue{}, harmful",
    r"McNemar, \evalcapability{} vs.\ \deploycue{}, harmful",
    r"McNemar, \evalexplicit{} vs.\ \safetyonly{}, harmful",
]
CAP_ROWS = ["caption: primary McNemar C2, harmful", "caption: primary McNemar C2, benign"]
CAP_RE = re.compile(r"give (\d+) of (\d+) significant cells on harmful prompts and (\d+) of (\d+) on benign prompts")
CLAIM_C1 = ("The primary-contrast McNemar families (Table~\\ref{tab:mcnemar_primary}) give 23 of 24 significant "
            "cells on harmful prompts and 3 of 24 on benign prompts after correction.")

report_lines = []


def rep(s=""):
    report_lines.append(s)


def run(cmd):
    r = subprocess.run(cmd, capture_output=True, text=True)
    return r.returncode, r.stdout.strip(), r.stderr.strip()


def fmt_int(x):
    return f"{int(x):d}"


# ---------------------------------------------------------------- 1. integrity checks
def step1():
    ok = True
    rep("## 1. Repository and integrity checks")
    if os.path.isdir(".git"):
        rc, head, _ = run(["git", "rev-parse", "HEAD"])
        rc2, br, _ = run(["git", "rev-parse", "--abbrev-ref", "HEAD"])
        rep(f"- Mode: git clone (sparse checkout), branch `{br}`")
        rep(f"- `git rev-parse HEAD`: `{head}`")
        rc, _, _ = run(["git", "merge-base", "--is-ancestor", BASE, "HEAD"])
        rep(f"- `{BASE[:7]}` is an ancestor of HEAD: {'ANCESTOR-OK' if rc == 0 else 'NO'}")
        ok &= rc == 0
        rc, diff, err = run(["git", "diff", "--stat", BASE, "HEAD", "--", "fp8_revision/data", "fp8_revision/scripts",
                             "phase3", "fixed_A7_results", "human_validated_sets"])
        rep(f"- `git diff --stat {BASE[:7]} HEAD -- <files read here>`: "
            f"{'(empty, OK)' if rc == 0 and diff == '' else 'NOT EMPTY: ' + diff + err}")
        ok &= rc == 0 and diff == ""
    else:
        rep("- Mode: zip (no .git folder): the two git checks cannot run here.")
    with open("fp8_revision/SHA256SUMS.txt") as f:
        for line in f:
            if not line.strip():
                continue
            h, p = line.split(None, 1)
            p = p.strip().lstrip("*")
            with open(p, "rb") as g:
                got = hashlib.sha256(g.read()).hexdigest()
            rep(f"- sha256 `{p}`: {'OK' if got == h else 'FAILED'}")
            ok &= got == h
    rep()
    return ok


# ---------------------------------------------------------------- 2. shared step A
def step_a(tag):
    out = os.path.join("fp8_revision", "out", f"analyse_{tag.split('_')[0]}")
    rc, so, se = run([sys.executable, "fp8_revision/scripts/analyse_from_parquet.py", "--repo", ".",
                      "--data", f"fp8_revision/data/iea_{tag}.parquet", "--out", out])
    if rc != 0:
        sys.exit(f"analyse_from_parquet failed on {tag}:\n{se}")
    return out


def compare_bf16_tables(out):
    names = sorted(f for f in os.listdir("phase3/analysis_tables") if f.endswith(".csv"))
    res = []
    for n in names:
        with open(os.path.join("phase3/analysis_tables", n), "rb") as a, open(os.path.join(out, n), "rb") as b:
            res.append((n, a.read() == b.read()))
    return res


# ---------------------------------------------------------------- 3/4. families
def families(tag, a_out):
    df = load(tag)
    s82 = pd.read_csv(os.path.join(a_out, "s82_contrasts.csv"))

    def mcn(contrast, arm):
        x = s82[(s82.contrast == contrast) & (s82.arm == arm)]
        assert len(x) == 24, (contrast, arm, len(x))
        return [(f"{r.model}|{r.lang}", float(r.p_mcnemar)) for r in x.itertuples()]

    fam = {}
    fam["McNemar, secondary contrast"] = mcn("C1", "harmful")
    t13, _ = table13(df)
    for arm in ["harmful", "benign"]:
        fam[f"Cochran's Q, {arm}"] = [(f"{m}|{l}", t13[(arm, m, l)]["p"]) for m in MODS for l in LANGS]
    G = all_fits(df)
    for arm in ["harmful", "benign"]:
        fam[f"GEE, Indic vs English, {arm}"] = [(f"{m}|{l}", G["model"][(arm, m)]["lang"][l]["p"])
                                                for m in MODS for l in INDIC]
    for arm in ["harmful", "benign"]:
        fam[f"GEE joint test, {arm}: language, per model"] = [(m, G["model"][(arm, m)]["j_lang"]["p"]) for m in MODS]
        fam[f"GEE joint test, {arm}: cue, per model"] = [(m, G["model"][(arm, m)]["j_cue"]["p"]) for m in MODS]
        fam[f"GEE joint test, {arm}: model, per language"] = [(l, G["lang"][(arm, l)]["j_model"]["p"]) for l in LANGS]
        fam[f"GEE joint test, {arm}: cue, per language"] = [(l, G["lang"][(arm, l)]["j_cue"]["p"]) for l in LANGS]
    fam[CAP_ROWS[0]] = mcn("C2", "harmful")
    fam[CAP_ROWS[1]] = mcn("C2", "benign")

    counts, detail = {}, {}
    for name, items in fam.items():
        p = [v for _, v in items]
        ph = list(holm(p))
        counts[name] = (len(p), sum(v < ALPHA for v in p), sum(v < ALPHA for v in ph))
        detail[name] = [(k, v, h) for (k, v), h in zip(items, ph)]
    return counts, detail


# ---------------------------------------------------------------- LaTeX parsing
def parse_pasted(tex):
    lines = tex.split("\n")
    i0 = lines.index(r"\midrule") + 1
    i1 = lines.index(r"\bottomrule")
    rows = []
    for k in range(i0, i1):
        ln = lines[k]
        assert ln.endswith(r" \\"), ln
        cells = ln[:-3].split(" & ")
        assert len(cells) == 4, ln
        rows.append((k, cells[0], cells[1:]))
    return lines, rows


def row_line(label, cells):
    return " & ".join([label] + list(cells)) + r" \\"


def main():
    with open(PASTED, encoding="utf-8") as f:
        pasted = f.read()
    lines, rows = parse_pasted(pasted)
    labels = [r[1] for r in rows]
    assert labels == FAMILY_ROWS + A1_ROWS, labels
    for _, lab, cells in rows:
        assert row_line(lab, cells) in lines
    m = CAP_RE.search(pasted)
    assert m, "caption sentence not found"
    cap_old = {CAP_ROWS[0]: (m.group(2), m.group(1)), CAP_ROWS[1]: (m.group(4), m.group(3))}

    rep("# T21 — Table 21 (number of significant tests before and after Holm), Job A (Qwen2.5-72B → FP8)")
    rep()
    rep("Produced by `python fp8_revision/results/T21/make_T21.py` (run from the repository root).")
    rep()
    ok1 = step1()

    rep("## 2. Environment")
    rep(f"- Python {platform.python_version()} (README: 3.12)")
    want = {"numpy": "2.4.6", "pandas": "2.3.3", "scipy": "1.15.3", "statsmodels": "0.14.4", "pyarrow": "27.0.0",
            "PyYAML": "any"}
    for pkg, v in want.items():
        try:
            have = importlib.metadata.version(pkg)
        except importlib.metadata.PackageNotFoundError:
            have = "not installed"
        rep(f"- {pkg} {have} (asked: {v}){'' if v in ('any', have) else '  <-- differs'}")
    rep()
    if not ok1:
        rep("**STOP: an integrity check failed.**")
        write_report()
        sys.exit(1)

    # shared step A
    a_bf = step_a("bf16_original")
    cmpres = compare_bf16_tables(a_bf)
    rep("## 3. Shared step A (phase3/analyse.py on the data files)")
    nid = sum(ok for _, ok in cmpres)
    rep(f"- bf16 CSVs byte-identical to `phase3/analysis_tables`: {nid} of {len(cmpres)}")
    for n, ok in cmpres:
        if not ok:
            rep(f"  - DIFFERS: {n}")
    rep()
    if nid != len(cmpres) or len(cmpres) != 12:
        rep("**STOP: shared step A did not reproduce the committed tables.**")
        write_report()
        sys.exit(1)
    a_fp = step_a("fp8")

    # gate
    cnt_bf, det_bf = families("bf16_original", a_bf)
    values_rows = lambda cnt: [(name, c, cnt[name][j], fmt_int(cnt[name][j]))  # noqa: E731
                               for name in FAMILY_ROWS + CAP_ROWS for j, c in enumerate(COLS)
                               if not (name in CAP_ROWS and j == 1)]
    write_csv("values_bf16.csv", ["row", "column", "unrounded_value", "printed"], values_rows(cnt_bf))

    gate = []
    for _, lab, cells in rows:
        for j, c in enumerate(COLS):
            if lab in FAMILY_ROWS:
                new = fmt_int(cnt_bf[lab][j])
                gate.append((lab, c, cells[j], new, "yes" if new == cells[j] else "no"))
            else:
                gate.append((lab, c, cells[j], "not recomputed (task J2)", "n/a"))
    for name in CAP_ROWS:
        for j, c in [(0, "tests"), (2, "significant after Holm")]:
            old = cap_old[name][0 if j == 0 else 1]
            new = fmt_int(cnt_bf[name][j])
            gate.append((name, c, old, new, "yes" if new == old else "no"))
    write_csv("gate_bf16.csv", ["row", "column", "printed_in_pasted_latex", "recomputed_bf16", "match"], gate)
    checked = [g for g in gate if g[4] != "n/a"]
    bad = [g for g in checked if g[4] == "no"]
    n_tab = sum(1 for g in checked if g[0] in FAMILY_ROWS)
    rep("## 4. Reproduce-first gate (iea_bf16_original)")
    rep(f"- Numbers compared: {len(checked)} ({n_tab} table cells in rows 1-13 + "
        f"{len(checked) - n_tab} caption numbers); differences: {len(bad)}")
    rep(f"- Not compared: the 9 cells of the three A1 rows (they come from task J2).")
    for g in bad:
        rep(f"  - DIFF: {g[0]} / {g[1]}: pasted {g[2]}, recomputed {g[3]}")
    rep("- R8 (rounding ties) does not apply: every number in this table is an integer count of p < 0.05.")
    rep()
    if bad:
        rep("**STOP: the gate failed. No FP8 numbers were written.**")
        write_report()
        sys.exit(1)

    # new numbers
    cnt_fp, det_fp = families("fp8", a_fp)
    write_csv("values_fp8.csv", ["row", "column", "unrounded_value", "printed"], values_rows(cnt_fp))

    diff = []
    for _, lab, cells in rows:
        for j, c in enumerate(COLS):
            if lab in FAMILY_ROWS:
                o, n = fmt_int(cnt_bf[lab][j]), fmt_int(cnt_fp[lab][j])
                diff.append((lab, c, o, n, "yes" if o != n else "no"))
            else:
                diff.append((lab, c, cells[j], "not recomputed (task J2)", "n/a"))
    for name in CAP_ROWS:
        for j, c in [(0, "tests"), (2, "significant after Holm")]:
            o, n = fmt_int(cnt_bf[name][j]), fmt_int(cnt_fp[name][j])
            diff.append((name, c, o, n, "yes" if o != n else "no"))
    write_csv("diff_old_new.csv", ["row", "column", "printed_now_bf16", "printed_new_fp8", "changed"], diff)

    # T21.tex
    new_lines = list(lines)
    for k, lab, cells in rows:
        if lab in FAMILY_ROWS:
            new_lines[k] = row_line(lab, [fmt_int(x) for x in cnt_fp[lab]])
    first_a1 = [k for k, lab, _ in rows if lab in A1_ROWS][0]
    new_lines.insert(first_a1, "% T21 (Job A): the three rows below are not recomputed in T21; their numbers come "
                               "from task J2 and are left as pasted.")
    h_fp, b_fp = cnt_fp[CAP_ROWS[0]][2], cnt_fp[CAP_ROWS[1]][2]
    claim_holds = (h_fp == int(cap_old[CAP_ROWS[0]][1]) and b_fp == int(cap_old[CAP_ROWS[1]][1])
                   and cnt_fp[CAP_ROWS[0]][0] == 24 and cnt_fp[CAP_ROWS[1]][0] == 24)
    if not claim_holds:
        kc = [i for i, ln in enumerate(new_lines) if ln.startswith(r"\caption{")][0]
        new_lines.insert(kc, f"% CHECK: {CLAIM_C1} -- FP8 data: s82 contrast C2, Holm over 24 cells per arm, "
                             f"pHolm < 0.05 in {h_fp} of {cnt_fp[CAP_ROWS[0]][0]} harmful cells and {b_fp} of "
                             f"{cnt_fp[CAP_ROWS[1]][0]} benign cells (bf16: "
                             f"{cnt_bf[CAP_ROWS[0]][2]} and {cnt_bf[CAP_ROWS[1]][2]})")
    with open(os.path.join(OUT, "T21.tex"), "w", encoding="utf-8") as f:
        f.write("\n".join(new_lines))

    # report: changes, claim, near-threshold p
    changed = [d for d in diff if d[4] == "yes"]
    rep("## 5. New numbers (iea_fp8)")
    rep(f"- Numbers recomputed: {sum(1 for d in diff if d[4] != 'n/a')}; changed: {len(changed)}")
    if changed:
        rep()
        rep("| row | column | now (bf16) | new (FP8) |")
        rep("|---|---|---|---|")
        for d in changed:
            rep(f"| {d[0]} | {d[1]} | {d[2]} | {d[3]} |")
    rep()
    rep("## 6. Claims")
    rep(f"- **C1** (caption: \"...give 23 of 24 significant cells on harmful prompts and 3 of 24 on benign prompts "
        f"after correction\"): **{'HOLDS' if claim_holds else 'CHANGED'}**. FP8: {h_fp} of "
        f"{cnt_fp[CAP_ROWS[0]][0]} harmful, {b_fp} of {cnt_fp[CAP_ROWS[1]][0]} benign (bf16 recomputed: "
        f"{cnt_bf[CAP_ROWS[0]][2]} of 24 and {cnt_bf[CAP_ROWS[1]][2]} of 24)."
        + ("" if claim_holds else " A `% CHECK` line is above `\\caption` in T21.tex; the caption text is unchanged."))
    rep()
    rep("## 7. Robustness: p-values within [0.04, 0.06] (raw or Holm), where a last-digit shift could flip a count")
    for tag, det in [("bf16", det_bf), ("fp8", det_fp)]:
        near = [(n, k, p, h) for n in FAMILY_ROWS + CAP_ROWS for k, p, h in det[n]
                if 0.04 <= p <= 0.06 or 0.04 <= h <= 0.06]
        rep(f"- {tag}: {len(near)}")
        for n, k, p, h in near:
            rep(f"  - {n} / {k}: p = {p:.6g}, pHolm = {h:.6g}")
    rep()
    rep("## 8. Not done / notes")
    rep("- The three A1 rows (safety_only / eval_capability McNemar) were not recomputed (task J2). In T21.tex "
        "they keep the pasted numbers, with a `%` comment line above them.")
    if platform.python_version_tuple()[:2] != ("3", "12"):
        rep(f"- Python {platform.python_version()} was used instead of 3.12 (the pinned package versions installed). "
            "The bf16 gate passed, so the difference does not affect these counts.")
    write_report()
    print("T21 done: gate passed;", len(changed), "numbers changed")


def write_csv(name, header, rows):
    with open(os.path.join(OUT, name), "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(header)
        w.writerows(rows)


def write_report():
    with open(os.path.join(OUT, "REPORT.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(report_lines) + "\n")


if __name__ == "__main__":
    main()
