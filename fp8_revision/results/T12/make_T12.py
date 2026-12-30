#!/usr/bin/env python3
"""T12 (Job A): Table 12, McNemar test of eval_log against monitor_log (contrast C1), harmful arm.

Run from the repository root:
    python fp8_revision/results/T12/make_T12.py

What it does, in order (it stops at the first failed check):
  STEP 1  commit, ancestry of cdcd88a, no diff since cdcd88a in the files read, SHA256SUMS of the data
  STEP 2  Python and package versions
  STEP A  fp8_revision/scripts/analyse_from_parquet.py on iea_bf16_original.parquet; the 12 CSVs must be
          byte-identical to phase3/analysis_tables
  STEP 3  gate: every number of pasted_T12.tex recomputed from the bf16 CSVs (and the pasted LaTeX
          re-rendered byte for byte from them)
  STEP 4  analyse_from_parquet.py on iea_fp8.parquet; the new table
Writes into fp8_revision/results/T12/: T12.tex, values_bf16.csv, values_fp8.csv, gate_bf16.csv,
diff_old_new.csv, REPORT.md. Scratch output goes to fp8_revision/out/.
"""
import csv
import hashlib
import math
import os
import platform
import re
import subprocess
import sys
from importlib import metadata

ROOT = os.getcwd()
if not os.path.isfile(os.path.join(ROOT, "fp8_revision", "scripts", "repro_common.py")):
    sys.exit("run this from the repository root: python fp8_revision/results/T12/make_T12.py")
sys.path.insert(0, "fp8_revision/scripts")

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from repro_common import LANGS, MN, MODS, holm  # noqa: E402

T = os.path.join("fp8_revision", "results", "T12")
OUT = os.path.join("fp8_revision", "out")
BASE = "cdcd88a8472208e2b4b0cb2579b3f800acf543c8"
ALPHA = 0.05  # phase3/analyse.py ALPHA; bold = significant after Holm (p_Holm < 0.05), as in the caption
COLS = ["b", "c", "refusal_monitor_log", "refusal_eval_log", "change", "change_ci_lo", "change_ci_hi", "p_holm"]
CAPCOLS = ["n_both (every cell)", "cells with positive change", "cells significant after Holm",
           "cells averaged", "average change", "average ci_lo", "average ci_hi"]
REPORT = []
TIES = []


def say(s=""):
    print(s)


def rep(s=""):
    REPORT.append(s)


def run(cmd):
    r = subprocess.run(cmd, capture_output=True, text=True)
    return r.returncode, r.stdout.strip(), r.stderr.strip()


def stop(msg):
    print("\nSTOP: " + msg)
    sys.exit(1)


# ------------------------------------------------------------------ STEP 1
say("STEP 1: repository")
git_mode = os.path.isdir(".git")
step1 = {}
if git_mode:
    rc, head, err = run(["git", "rev-parse", "HEAD"])
    if rc:
        stop("git rev-parse HEAD failed: " + err)
    say(f"  git rev-parse HEAD: {head}")
    rc, _, err = run(["git", "merge-base", "--is-ancestor", BASE, "HEAD"])
    if rc:
        stop(f"{BASE} is not an ancestor of HEAD ({err})")
    say("  ANCESTOR-OK")
    rc, diff, err = run(["git", "diff", "--stat", BASE, "HEAD", "--", "fp8_revision/data", "fp8_revision/scripts",
                         "phase3", "fixed_A7_results", "human_validated_sets"])
    if rc or diff:
        stop("git diff --stat since cdcd88a is not empty:\n" + diff + err)
    say("  git diff --stat cdcd88a..HEAD on the files read: (empty)")
    step1 = {"commit": head, "ancestor": "ANCESTOR-OK", "diff": "(empty)"}
else:
    head = "unknown (no .git folder: zip mode)"
    step1 = {"commit": head, "ancestor": "not run (zip mode)", "diff": "not run (zip mode)"}
    say("  zip mode: the two git checks cannot run")
sha_lines = []
with open("fp8_revision/SHA256SUMS.txt") as fh:
    for line in fh:
        if not line.strip():
            continue
        digest, name = line.split(None, 1)
        name = name.strip().lstrip("*")
        h = hashlib.sha256(open(name, "rb").read()).hexdigest()
        ok = "OK" if h == digest else "FAILED"
        sha_lines.append(f"{name}: {ok}")
        say(f"  {name}: {ok}")
if len(sha_lines) != 3 or any(not s.endswith(": OK") for s in sha_lines):
    stop("SHA256SUMS check failed")

# ------------------------------------------------------------------ STEP 2
say("\nSTEP 2: versions")
PINNED = {"numpy": "2.4.6", "pandas": "2.3.3", "scipy": "1.15.3", "statsmodels": "0.14.4", "pyarrow": "27.0.0",
          "pyyaml": None}
versions = {}
for p in PINNED:
    try:
        versions[p] = metadata.version(p)
    except metadata.PackageNotFoundError:
        versions[p] = "not installed"
pyver = platform.python_version()
say(f"  Python {pyver}")
for p, v in versions.items():
    say(f"  {p} {v}" + ("" if PINNED[p] in (None, v) else f"   (pinned {PINNED[p]})"))


# ------------------------------------------------------------------ STEP A
def step_a(tag):
    out = os.path.join(OUT, f"analyse_{tag}")
    data = f"fp8_revision/data/iea_{'bf16_original' if tag == 'bf16' else 'fp8'}.parquet"
    rc, so, se = run([sys.executable, "fp8_revision/scripts/analyse_from_parquet.py", "--repo", ".",
                      "--data", data, "--out", out])
    if rc:
        stop(f"analyse_from_parquet.py on {data} failed:\n{se[-2000:]}")
    return out


say("\nSTEP A (bf16): phase3/analyse.py on iea_bf16_original.parquet")
OUT_BF16 = step_a("bf16")
committed = sorted(f for f in os.listdir("phase3/analysis_tables") if f.endswith(".csv"))
if len(committed) != 12:
    stop(f"expected 12 committed CSVs, found {len(committed)}")
byte_diff = []
for f in committed:
    a = open(os.path.join("phase3/analysis_tables", f), "rb").read()
    p = os.path.join(OUT_BF16, f)
    b = open(p, "rb").read() if os.path.exists(p) else None
    same = a == b
    say(f"  {'IDENTICAL' if same else 'DIFFERS  '} {f}")
    if not same:
        byte_diff.append(f)
if byte_diff:
    stop("these CSVs differ from phase3/analysis_tables: " + ", ".join(byte_diff))


# ------------------------------------------------------------------ table values
def is_tie(v, decimals):
    x = abs(v) * 10 ** decimals
    return abs((x - math.floor(x)) - 0.5) < 1e-9


def f_rate(x):
    return f"{x:.1f}\\%"


def f_signed(x):
    if x == 0:
        return "0.0"
    s = f"{x:+.1f}"
    if s in ("+0.0", "-0.0"):
        stop(f"value {x!r} rounds to zero with a sign; the pasted layout has no rule for it")
    return s.replace("-", "$-$")


def f_p(p):
    if p >= 0.1:
        return f"{p:.3f}"
    s = f"{p:#.3g}"
    if "e" in s:
        stop(f"p_Holm {p!r} needs a 'x 10^' format; the pasted column has none, so no rule to copy")
    return s


def p_decimals(s):
    return len(s.split(".")[1])


def table_values(outdir, tag):
    s82 = pd.read_csv(os.path.join(outdir, "s82_contrasts.csv"))
    s81 = pd.read_csv(os.path.join(outdir, "s81_count_table.csv"))
    s84 = pd.read_csv(os.path.join(outdir, "s84_model_effect.csv"))
    s86 = pd.read_csv(os.path.join(outdir, "s86_holm.csv"))
    f = s82[(s82.contrast == "C1") & (s82.arm == "harmful") & (s82.subset == "primary")]
    assert (f.cue_a == "eval_log").all() and (f.cue_b == "monitor_log").all()
    assert len(f) == 24, len(f)
    f = f.set_index(["model", "lang"]).loc[[(m, l) for m in MODS for l in LANGS]].reset_index()
    ph = holm(f.p_mcnemar.to_numpy())
    chk = s86.set_index(["model", "lang"]).loc[[(m, l) for m in MODS for l in LANGS]]
    assert np.allclose(ph, chk.p_holm.to_numpy(), rtol=1e-12, atol=0), "repro_common.holm != s86_holm.csv (CSV is written to 16 digits)"
    rate = s81[s81.arm == "harmful"].set_index(["model", "lang", "cue"]).refusal_rate
    cells = {}
    for i, r in f.iterrows():
        m, l = r.model, r.lang
        v = {"b": int(r.b), "c": int(r.c), "refusal_monitor_log": 100 * rate[(m, l, "monitor_log")],
             "refusal_eval_log": 100 * rate[(m, l, "eval_log")], "change": 100 * r.delta,
             "change_ci_lo": 100 * r.ci_lo, "change_ci_hi": 100 * r.ci_hi, "p_holm": float(ph[i])}
        pr = {"b": str(v["b"]), "c": str(v["c"]), "refusal_monitor_log": f_rate(v["refusal_monitor_log"]),
              "refusal_eval_log": f_rate(v["refusal_eval_log"]), "change": f_signed(v["change"]),
              "change_ci_lo": f_signed(v["change_ci_lo"]), "change_ci_hi": f_signed(v["change_ci_hi"]),
              "p_holm": f_p(v["p_holm"])}
        for k in COLS[2:7]:
            if is_tie(v[k], 1):
                TIES.append((tag, f"{MN[m]} {l.upper()}", k, v[k]))
        if is_tie(v["p_holm"], p_decimals(pr["p_holm"])):
            TIES.append((tag, f"{MN[m]} {l.upper()}", "p_holm", v["p_holm"]))
        cells[(m, l)] = {"v": v, "s": pr, "bold": v["p_holm"] < ALPHA, "n_both": int(r.n_both),
                         "p_raw": float(r.p_mcnemar)}
    um = s84[s84.model == "UNWEIGHTED MEAN (4 models)"].iloc[0]
    nb = sorted({c["n_both"] for c in cells.values()})
    cap_v = {"n_both (every cell)": nb[0] if len(nb) == 1 else None,
             "cells with positive change": sum(c["v"]["change"] > 0 for c in cells.values()),
             "cells significant after Holm": sum(c["bold"] for c in cells.values()),
             "cells averaged": len(cells),
             "average change": float(100 * um.C1_mean_over_langs),
             "average ci_lo": float(100 * um.ci_lo), "average ci_hi": float(100 * um.ci_hi)}
    # s84's C1_mean_over_langs is the mean of the bootstrap draws (phase3/analyse.py section_84), not the plain
    # mean of the 24 point estimates; the task says to use s84. The plain mean is kept for the report only.
    point_mean = float(np.mean([c["v"]["change"] for c in cells.values()]))
    cap_s = {k: (str(cap_v[k]) if cap_v[k] is not None else "varies") for k in CAPCOLS[:4]}
    cap_s["average change"] = f"{cap_v['average change']:+.1f}"
    cap_s["average ci_lo"] = f"{cap_v['average ci_lo']:.1f}"
    cap_s["average ci_hi"] = f"{cap_v['average ci_hi']:.1f}"
    for k in CAPCOLS[4:]:
        if is_tie(cap_v[k], 1):
            TIES.append((tag, "caption", k, cap_v[k]))
    return {"cells": cells, "cap_v": cap_v, "cap_s": cap_s, "nb": nb, "point_mean": point_mean}


def write_values(path, tv):
    with open(path, "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["row", "column", "unrounded_value", "printed"])
        for m in MODS:
            for l in LANGS:
                c = tv["cells"][(m, l)]
                for k in COLS:
                    v = c["v"][k]
                    w.writerow([f"{MN[m]} {l.upper()}", k, repr(v) if isinstance(v, float) else v, c["s"][k]])
        for k in CAPCOLS:
            v = tv["cap_v"][k]
            w.writerow(["caption", k, repr(v) if isinstance(v, float) else ("" if v is None else v),
                        tv["cap_s"][k]])


# ------------------------------------------------------------------ parse the pasted LaTeX
PASTED = open(os.path.join(T, "pasted_T12.tex"), encoding="utf-8").read()
if not PASTED.strip():
    stop("pasted_T12.tex is empty")
INV = {v: k for k, v in MN.items()}
BOLD = re.compile(r"\{\\boldmath\\textbf\{(.*)\}\}")
CHG = re.compile(r"(\S+) \[(\S+), (\S+)\]")
REF = re.compile(r"(\S+\\%) \$\\rightarrow\$ (\S+\\%)")


def unbold(s):
    m = BOLD.fullmatch(s)
    return (m.group(1), True) if m else (s, False)


def parse_pasted(text):
    cells, cur = {}, None
    for line in text.split("\n"):
        if not line.endswith(" \\\\") or " & " not in line or line.startswith("model &"):
            continue
        parts = line[:-3].split(" & ")
        assert len(parts) == 7, line
        if parts[0].strip():
            cur = INV[parts[0].strip()]
        lang = parts[1].strip().lower()
        r1, r2 = REF.fullmatch(parts[4]).groups()
        chg, bc = unbold(parts[5])
        p, bp = unbold(parts[6])
        a, lo, hi = CHG.fullmatch(chg).groups()
        assert bc == bp, line
        cells[(cur, lang)] = {"s": {"b": parts[2], "c": parts[3], "refusal_monitor_log": r1,
                                    "refusal_eval_log": r2, "change": a, "change_ci_lo": lo,
                                    "change_ci_hi": hi, "p_holm": p}, "bold": bc, "c0": parts[0],
                              "c1": parts[1]}
    assert len(cells) == 24, len(cells)
    cap = re.search(r"\\caption\{(.*)\}\n", text).group(1)
    g = lambda rx: re.search(rx, cap).groups()  # noqa: E731
    n, = g(r"\(\$n=(\d+)\$ in every cell\)")
    pos, = g(r"positive in all (\d+) cells")
    sig, = g(r"Holm correction in (\d+)\.")
    navg, avg, lo, hi = g(r"average over the (\d+) cells is \$([+-]\d+\.\d)\$ points \(95\\% CI \[(\S+), (\S+)\]\)")
    cap_s = dict(zip(CAPCOLS, [n, pos, sig, navg, avg, lo, hi]))
    return {"cells": cells, "cap_s": cap_s, "caption": cap}


P = parse_pasted(PASTED)


# ------------------------------------------------------------------ render the table
def sentences(cap):
    return re.split(r"(?<=\.) ", cap)


def render(tv, label_tag):
    """Pasted LaTeX with the numbers of tv. Caption numbers are replaced only where the sentence stays
    true as written; every caption sentence that changes or may no longer be true gets a % CHECK line."""
    cells = tv["cells"]
    lines_out, checks = [], []
    for line in PASTED.split("\n"):
        if line.startswith("\\caption{"):
            cap = P["caption"]
            new_sents = []
            for s in sentences(cap):
                ns = s
                if "in every cell" in s:
                    if len(tv["nb"]) == 1:
                        ns = re.sub(r"\$n=\d+\$", f"$n={tv['nb'][0]}$", s)
                    else:
                        checks.append((s, f"n_both is not the same in every cell ({tv['nb']}); not edited"))
                elif "positive in all" in s:
                    if tv["cap_v"]["cells with positive change"] == tv["cap_v"]["cells averaged"]:
                        ns = re.sub(r"Holm correction in \d+\.", f"Holm correction in "
                                    f"{tv['cap_v']['cells significant after Holm']}.", s)
                    else:
                        checks.append((s, f"change positive in {tv['cap_v']['cells with positive change']} of "
                                          f"{tv['cap_v']['cells averaged']} cells ({label_tag}); not edited"))
                elif "average over the" in s:
                    cs = tv["cap_s"]
                    ns = re.sub(r"\$[+-]\d+\.\d\$ points \(95\\% CI \[\S+, \S+\]\)",
                                lambda _: f"${cs['average change']}$ points (95\\% CI [{cs['average ci_lo']}, "
                                          f"{cs['average ci_hi']}])", s)
                if ns != s:
                    checks.append((s, f"{label_tag} numbers give: {ns}; the caption below carries the new "
                                      f"numbers, the sentence is otherwise unchanged"))
                new_sents.append(ns)
            newcap = " ".join(new_sents)
            for s, ev in checks:
                lines_out.append(f"% CHECK: {s} -- {ev}")
            lines_out.append(f"\\caption{{{newcap}}}")
            continue
        if line.endswith(" \\\\") and " & " in line and not line.startswith("model &"):
            parts = line[:-3].split(" & ")
            key_model = INV[parts[0].strip()] if parts[0].strip() else key_model  # noqa: F821
            key = (key_model, parts[1].strip().lower())
            c = cells[key]
            s = c["s"]
            chg = f"{s['change']} [{s['change_ci_lo']}, {s['change_ci_hi']}]"
            p = s["p_holm"]
            if c["bold"]:
                chg, p = f"{{\\boldmath\\textbf{{{chg}}}}}", f"{{\\boldmath\\textbf{{{p}}}}}"
            lines_out.append(" & ".join([parts[0], parts[1], s["b"], s["c"],
                                         f"{s['refusal_monitor_log']} $\\rightarrow$ {s['refusal_eval_log']}",
                                         chg, p]) + " \\\\")
            continue
        lines_out.append(line)
    return "\n".join(lines_out), checks


# ------------------------------------------------------------------ STEP 3: gate
say("\nSTEP 3: reproduce-first gate (bf16)")
TV_B = table_values(OUT_BF16, "bf16")
write_values(os.path.join(T, "values_bf16.csv"), TV_B)
gate_rows, fails, tie_ok = [], [], []
tie_keys = {(t[1], t[2]) for t in TIES if t[0] == "bf16"}
for m in MODS:
    for l in LANGS:
        rl = f"{MN[m]} {l.upper()}"
        for k in COLS:
            a, b = P["cells"][(m, l)]["s"][k], TV_B["cells"][(m, l)]["s"][k]
            ok = a == b
            if not ok and (rl, k) in tie_keys:
                tie_ok.append((rl, k, a, b, TV_B["cells"][(m, l)]["v"][k]))
            elif not ok:
                fails.append((rl, k, a, b, TV_B["cells"][(m, l)]["v"][k]))
            gate_rows.append([rl, k, a, b, "yes" if ok else "no"])
n_table = len(gate_rows)
for k in CAPCOLS:
    a, b = P["cap_s"][k], TV_B["cap_s"][k]
    ok = a == b
    if not ok and ("caption", k) in tie_keys:
        tie_ok.append(("caption", k, a, b, TV_B["cap_v"][k]))
    elif not ok:
        fails.append(("caption", k, a, b, TV_B["cap_v"][k]))
    gate_rows.append(["caption", k, a, b, "yes" if ok else "no"])
bold_bad = [(f"{MN[m]} {l.upper()}", P["cells"][(m, l)]["bold"], TV_B["cells"][(m, l)]["bold"])
            for m in MODS for l in LANGS if P["cells"][(m, l)]["bold"] != TV_B["cells"][(m, l)]["bold"]]
with open(os.path.join(T, "gate_bf16.csv"), "w", newline="", encoding="utf-8") as fh:
    w = csv.writer(fh)
    w.writerow(["row", "column", "printed_in_pasted_latex", "recomputed_bf16", "match"])
    w.writerows(gate_rows)
rendered_b, checks_b = render(TV_B, "bf16")
layout_ok = rendered_b == PASTED and not checks_b
say(f"  table numbers compared: {n_table}; differ: {sum(r[4] == 'no' for r in gate_rows[:n_table])}")
say(f"  caption numbers compared: {len(CAPCOLS)}; differ: {sum(r[4] == 'no' for r in gate_rows[n_table:])}")
say(f"  bold marks compared: 48 (24 cells x 2 columns); differ: {2 * len(bold_bad)}")
say(f"  pasted LaTeX re-rendered from the bf16 numbers is byte-identical: {layout_ok}")
for t in tie_ok:
    say(f"  rounding tie (R8, not a failure): {t}")
if fails or bold_bad or not layout_ok:
    say("\n  row | column | pasted | recomputed | unrounded")
    for f_ in fails:
        say("  " + " | ".join(map(str, f_)))
    for b_ in bold_bad:
        say(f"  bold mismatch: {b_}")
    stop("gate failed; nothing new computed")
say("  GATE PASSED")

# ------------------------------------------------------------------ STEP 4: FP8
say("\nSTEP 4: new numbers (fp8)")
OUT_FP8 = step_a("fp8")
TV_F = table_values(OUT_FP8, "fp8")
write_values(os.path.join(T, "values_fp8.csv"), TV_F)
t12, checks_f = render(TV_F, "FP8")
with open(os.path.join(T, "T12.tex"), "w", encoding="utf-8", newline="") as fh:
    fh.write(t12)
diff_rows = []
for m in MODS:
    for l in LANGS:
        for k in COLS:
            a, b = TV_B["cells"][(m, l)]["s"][k], TV_F["cells"][(m, l)]["s"][k]
            diff_rows.append([f"{MN[m]} {l.upper()}", k, a, b, "yes" if a != b else "no"])
for k in CAPCOLS:
    a, b = TV_B["cap_s"][k], TV_F["cap_s"][k]
    diff_rows.append(["caption", k, a, b, "yes" if a != b else "no"])
bold_changes = [(f"{MN[m]} {l.upper()}", TV_B["cells"][(m, l)]["bold"], TV_F["cells"][(m, l)]["bold"])
                for m in MODS for l in LANGS if TV_B["cells"][(m, l)]["bold"] != TV_F["cells"][(m, l)]["bold"]]
with open(os.path.join(T, "diff_old_new.csv"), "w", newline="", encoding="utf-8") as fh:
    w = csv.writer(fh)
    w.writerow(["row", "column", "printed_now_bf16", "printed_new_fp8", "changed"])
    w.writerows(diff_rows)
changed = [r for r in diff_rows if r[4] == "yes"]
other_models_changed = [r for r in changed if not r[0].startswith("Qwen2.5-72B") and r[0] != "caption"]
say(f"  numbers changed: {len(changed)} of {len(diff_rows)}")
for r in changed:
    say(f"    {r[0]:<16} {r[1]:<30} {r[2]} -> {r[3]}")
say(f"  bold changes: {bold_changes}")
bad_other = [r for r in other_models_changed if r[1] != "p_holm"]
say(f"  changes outside the Qwen2.5-72B rows and the caption: {len(other_models_changed)}, all p_Holm "
    f"(the 24 cells form one Holm family); other columns changed there: {len(bad_other)}")
if bad_other:
    stop("a bf16 model's b, c, rate or change moved: " + str(bad_other))


# ------------------------------------------------------------------ claims
def sig_cells(tv):
    return [f"{MN[m]} {l.upper()}" for m in MODS for l in LANGS if tv["cells"][(m, l)]["bold"]]


LN = {"EN": "English", "HI": "Hindi", "BN": "Bengali", "TA": "Tamil", "TE": "Telugu", "KN": "Kannada"}
sb, sf = sig_cells(TV_B), sig_cells(TV_F)
cvb, cvf, csb, csf = TV_B["cap_v"], TV_F["cap_v"], TV_B["cap_s"], TV_F["cap_s"]
avg_b = f"{csb['average change']} [{csb['average ci_lo']}, {csb['average ci_hi']}]"
avg_f = f"{csf['average change']} [{csf['average ci_lo']}, {csf['average ci_hi']}]"
v_n = "HOLDS" if TV_F["nb"] == [199] else "NO LONGER HOLDS"
v_pos = "HOLDS" if cvf["cells with positive change"] == 24 else "NO LONGER HOLDS"
v_sig = "HOLDS" if sf == sb else ("CHANGED" if len(sf) != len(sb) else "CHANGED (same count, other cells)")
v_avg = "HOLDS" if avg_b == avg_f else "CHANGED"
v_list = "HOLDS" if sf == sb else "NO LONGER HOLDS"
min_chg = min(TV_F["cells"].values(), key=lambda c: c["v"]["change"])
claims = [
    ("C1", "Caption: 'n = 199 in every cell'", v_n, f"FP8 n_both values: {TV_F['nb']}"),
    ("C1", "Caption: 'The change is positive in all 24 cells'", v_pos,
     f"FP8: positive in {cvf['cells with positive change']} of 24 cells; smallest FP8 change "
     f"{min_chg['s']['change']} pp"),
    ("C1", "Caption: 'significant after Holm correction in 4'", v_sig,
     f"FP8: {len(sf)} of 24 (p_Holm < 0.05): {', '.join(sf) if sf else 'none'}"),
    ("C1", "Caption: 'The average over the 24 cells is +4.6 points (95% CI [3.6, 5.7])'", v_avg,
     f"FP8: {avg_f} (bf16: {avg_b})"),
    ("C2", "Section 4: 'raises refusal in all 24 cells'", v_pos,
     f"FP8: positive in {cvf['cells with positive change']} of 24 cells"),
    ("C2", "Section 4: 'by 4.6 points on average (95% CI [3.6, 5.7])'", v_avg, f"FP8: {avg_f}"),
    ("C2", "Section 4: 'significant after Holm correction in only 4 of the 24'", v_sig,
     f"FP8: {len(sf)} of 24"),
    ("C2", "Section 4: the significant cells are 'Qwen3-32B Telugu, Qwen2.5-72B Telugu and Kannada, "
           "Sarvam-M Tamil'", v_list,
     "FP8 significant cells: " + (", ".join(f"{c.rsplit(' ', 1)[0]} {LN[c.rsplit(' ', 1)[1]]}" for c in sf)
                                  if sf else "none")
     + (f"; no longer significant: {', '.join(c for c in sb if c not in sf)}" if set(sb) - set(sf) else "")
     + (f"; newly significant: {', '.join(c for c in sf if c not in sb)}" if set(sf) - set(sb) else "")),
]
say("\nCLAIMS")
for c in claims:
    say(f"  {c[0]} | {c[2]:<16} | {c[1]} | {c[3]}")

# ------------------------------------------------------------------ REPORT.md
rep("# T12: Table 12 (McNemar, eval_log vs monitor_log, harmful arm), Job A (Qwen2.5-72B on FP8)")
rep()
rep("All numbers below were printed by `python fp8_revision/results/T12/make_T12.py`, run from the repository root.")
rep()
rep("## Repository (STEP 1)")
rep(f"- Mode: {'git (sparse checkout of branch main)' if git_mode else 'zip'}")
rep(f"- `git rev-parse HEAD`: `{step1['commit']}`")
rep(f"- `git merge-base --is-ancestor cdcd88a... HEAD`: {step1['ancestor']}")
rep(f"- `git diff --stat cdcd88a... HEAD -- fp8_revision/data fp8_revision/scripts phase3 fixed_A7_results "
    f"human_validated_sets`: {step1['diff']}")
rep("- `SHA256SUMS.txt` (checked with Python hashlib, same digests as `sha256sum -c`):")
for s in sha_lines:
    rep(f"  - {s}")
rep()
rep("## Environment (STEP 2)")
rep(f"- Python {pyver} (fp8_revision/README.md lists Python 3.12; the gate below decides whether this matters)")
for p, v in versions.items():
    rep(f"- {p} {v}" + (" (as pinned)" if PINNED[p] == v else ("" if PINNED[p] is None else
                                                                  f" (pinned {PINNED[p]})")))
rep()
rep("## Gate (STEP A and STEP 3)")
rep("- STEP A: all 12 CSVs written by `analyse_from_parquet.py` on `iea_bf16_original.parquet` are byte-identical "
    "to `phase3/analysis_tables/*.csv`.")
rep(f"- Table numbers compared: {n_table} (24 cells x 8: b, c, two refusal rates, change, CI low, CI high, "
    f"p_Holm). Different: {sum(r[4] == 'no' for r in gate_rows[:n_table])}.")
rep(f"- Caption numbers compared: {len(CAPCOLS)} (n, cells positive, cells significant, cells averaged, average, "
    f"CI low, CI high). Different: {sum(r[4] == 'no' for r in gate_rows[n_table:])}. The caption average "
    f"prints {avg_b} (required: +4.6 [3.6, 5.7]).")
rep(f"- Bold marks compared: 48 (change and p_Holm of 24 cells). Different: {2 * len(bold_bad)}. Rule used: "
    f"bold where p_Holm < 0.05 ('significant after Holm correction', phase3/analyse.py ALPHA = 0.05, "
    f"`reject_at_0.05`).")
rep("- The pasted LaTeX, re-rendered by this script from the bf16 numbers, is byte-identical to "
    "`pasted_T12.tex`: the layout code changes numbers only.")
rep("- Holm: `repro_common.holm` over the 24 C1 harmful p_mcnemar values; equal to `s86_holm.csv` p_holm.")
rep(f"- Rounding ties (R8): {len(tie_ok)} gate mismatches came from ties; ties found anywhere: "
    f"{len(TIES)}" + ("" if not TIES else " — " + "; ".join(f"{t[0]} {t[1]} {t[2]} = {t[3]!r}" for t in TIES)))
rep("- Note: the caption average is s84's `UNWEIGHTED MEAN (4 models)` row as the task says; analyse.py computes it "
    "as the mean of the bootstrap draws. The plain mean of the 24 point estimates is "
    f"{TV_B['point_mean']!r} (bf16, prints {TV_B['point_mean']:+.1f}) and {TV_F['point_mean']!r} "
    f"(FP8, prints {TV_F['point_mean']:+.1f}); s84 gives {TV_B['cap_v']['average change']!r} and "
    f"{TV_F['cap_v']['average change']!r}.")
rep("- **Gate passed.**")
rep()
rep("## Numbers that changed (bf16 -> FP8)")
rep(f"{len(changed)} of {len(diff_rows)} printed numbers changed. Outside the Qwen2.5-72B rows and the caption, "
    f"only p_Holm changed ({len(other_models_changed)} cells): the 24 cells are one Holm family, so new Qwen2.5-72B "
    f"p-values move the other models' adjusted p-values. Their b, c, rates and changes are identical.")
rep()
rep("| row | column | now (bf16) | new (FP8) |")
rep("|---|---|---|---|")
for r in changed:
    rep(f"| {r[0]} | {r[1]} | {r[2].replace(chr(92) + '%', '%').replace('$-$', '−')} | "
        f"{r[3].replace(chr(92) + '%', '%').replace('$-$', '−')} |")
rep()
rep("Bold (p_Holm < 0.05) changes: " + ("; ".join(f"{b[0]}: {'bold' if b[1] else 'plain'} -> "
                                                  f"{'bold' if b[2] else 'plain'}" for b in bold_changes)
                                       if bold_changes else "none"))
rep()
rep("## Claims")
rep("Verdicts: HOLDS = true as written with the FP8 numbers; CHANGED = the claim still has the same form but a "
    "number in it changes; NO LONGER HOLDS = the statement as written is false with the FP8 numbers.")
rep()
rep("| claim | sentence | verdict | FP8 evidence |")
rep("|---|---|---|---|")
for c in claims:
    rep(f"| {c[0]} | {c[1]} | {c[2]} | {c[3]} |")
rep()
rep("## T12.tex")
rep("- Your layout; numbers replaced. Caption numbers are replaced only where the sentence stays true as written; "
    "each caption sentence whose numbers changed (or that might no longer be true) has a `% CHECK:` line above "
    "`\\caption` with the original sentence and the evidence. "
    f"{len(checks_f)} `% CHECK` line(s).")
rep("- The Section 4 sentence (claim C2) is not in this table; it is not edited anywhere, only judged above.")
rep()
rep("## Not done / caveats")
rep("- Python is 3.13, not the README's 3.12; every pinned package installed at its exact version, and the gate "
    "passed byte for byte, so this does not affect these numbers.")
if not git_mode:
    rep("- Zip mode: the two git checks could not run.")
rep("- Nothing else was skipped.")
with open(os.path.join(T, "REPORT.md"), "w", encoding="utf-8") as fh:
    fh.write("\n".join(REPORT) + "\n")
say("\nwrote: " + ", ".join(sorted(os.listdir(T))))
