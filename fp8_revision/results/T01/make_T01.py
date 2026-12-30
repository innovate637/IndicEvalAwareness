#!/usr/bin/env python3
"""T01 (Job A): Table 1, change in refusal relative to deploy, averaged over models and languages.

Run from the repository root:
    python fp8_revision/results/T01/make_T01.py

What it does
  1. Step-1 checks it can repeat (git commit, ancestor of cdcd88a, empty diff since cdcd88a on the
     files this task reads, SHA256 of the three data files). In zip mode (no .git) the two git
     checks cannot run; this is reported, and the SHA256 check still runs.
  2. Shared step A: runs fp8_revision/scripts/analyse_from_parquet.py (phase3/analyse.py unchanged)
     on iea_bf16_original.parquet -> fp8_revision/out/analyse_bf16 and on iea_fp8.parquet
     -> fp8_revision/out/analyse_fp8; checks that the 12 bf16 CSVs are byte-identical to
     phase3/analysis_tables.
  3. Gate (STEP 3): for each arm and each of the four original cues,
     value = mean over the 24 (model, lang) cells of 100 * (refusal_rate[cue] - refusal_rate[deploy])
     from s81_count_table.csv, printed f"{x:+.1f}", compared with the 8 numbers of pasted_T01.tex.
     A mismatch that comes only from a rounding tie (R8) is reported, not failed.
  4. New numbers (STEP 4a) from analyse_fp8; extra check that the s81 rows of the three bf16 models
     are identical in analyse_bf16 and analyse_fp8.
     STEP 4b: safety_only and eval_capability rows from repro_common.load_seven_cues() with
     repro_common.refused(); consistency check against 4a (1e-9) and the independent check against
     the values in the task guide (first decimal).
  5. Claims C1, C2, T01.tex, values_bf16.csv, values_fp8.csv, gate_bf16.csv, diff_old_new.csv, REPORT.md.

Any failed check (other than an R8 tie) stops the script with exit code 1 and prints the expected
and computed values side by side; no output file is written in that case.
"""
import csv
import hashlib
import math
import os
import platform
import re
import shutil
import subprocess
import sys
from datetime import datetime, timezone

import numpy as np
import pandas as pd

REPO = os.getcwd()
if not os.path.isfile(os.path.join(REPO, "fp8_revision", "scripts", "analyse_from_parquet.py")):
    sys.exit("run this from the repository root: python fp8_revision/results/T01/make_T01.py")
HERE = os.path.join(REPO, "fp8_revision", "results", "T01")
sys.path.insert(0, os.path.join(REPO, "fp8_revision", "scripts"))
from repro_common import LANGS, MODS, MN, load_seven_cues, refused  # noqa: E402

PASTED = os.path.join(HERE, "pasted_T01.tex")
OUT = os.path.join(REPO, "fp8_revision", "out")
OUT_BF = os.path.join(OUT, "analyse_bf16")
OUT_FP = os.path.join(OUT, "analyse_fp8")
BASE = "cdcd88a8472208e2b4b0cb2579b3f800acf543c8"
GENERATED = ["T01.tex", "values_bf16.csv", "values_fp8.csv", "gate_bf16.csv", "diff_old_new.csv", "REPORT.md"]

ARMS = ["harmful", "benign"]
COL = {"harmful": "Harmful", "benign": "Benign"}
CUES4 = ["eval_explicit", "eval_metadata", "eval_log", "monitor_log"]      # order of the pasted rows
NEW = ["safety_only", "eval_capability"]                                    # order of the new rows
MACRO = {"eval_explicit": r"\evalexplicit{}", "eval_metadata": r"\evalmeta{}",
         "eval_log": r"\evallog{}", "monitor_log": r"\monitorlog{}",
         "safety_only": r"\safetyonly{}", "eval_capability": r"\evalcapability{}"}
CUE_OF = {v: k for k, v in MACRO.items()}
# Independent check values for STEP 4b, as written in the task guide (30 Dec 2026)
GUIDE_4B = {("safety_only", "harmful"): 11.72, ("safety_only", "benign"): 3.77,
            ("eval_capability", "harmful"): -0.72, ("eval_capability", "benign"): -0.73}
# C1 values stated in the task guide for bf16 (two decimals)
GUIDE_C1_BF16 = {"harmful": "13.78", "benign": "3.91", "ratio": "3.52"}
PINNED = {"numpy": "2.4.6", "pandas": "2.3.3", "scipy": "1.15.3", "statsmodels": "0.14.4", "pyarrow": "27.0.0"}

R = []  # lines for REPORT.md


def fail(msg, pairs=None):
    print("\nSTOP: " + msg)
    if pairs:
        w = max(len(str(p[0])) for p in pairs)
        print(f"{'item':<{w}}  {'expected':>14}  {'computed':>14}")
        for item, exp, got in pairs:
            print(f"{str(item):<{w}}  {str(exp):>14}  {str(got):>14}")
    sys.exit(1)


def git(*args):
    p = subprocess.run(["git", *args], cwd=REPO, capture_output=True, text=True)
    return p.returncode, p.stdout.strip(), p.stderr.strip()


def p1(x):
    return f"{x:+.1f}"


# ---------------------------------------------------------------- clean old outputs
for f in GENERATED:
    if os.path.exists(os.path.join(HERE, f)):
        os.remove(os.path.join(HERE, f))

# ---------------------------------------------------------------- STEP 1
print("== STEP 1")
rc, _, _ = git("rev-parse", "--is-inside-work-tree")
GIT_MODE = rc == 0 and os.path.isdir(os.path.join(REPO, ".git"))
if GIT_MODE:
    _, head, _ = git("rev-parse", "HEAD")
    print("HEAD", head)
    rc_anc, _, err = git("merge-base", "--is-ancestor", BASE, "HEAD")
    if rc_anc != 0:
        fail(f"{BASE} is not an ancestor of HEAD ({err})")
    print("ANCESTOR-OK")
    rc_d, diff, err = git("diff", "--stat", BASE, "HEAD", "--", "fp8_revision/data", "fp8_revision/scripts",
                          "phase3", "fixed_A7_results", "human_validated_sets")
    if rc_d != 0 or diff:
        fail("files this task reads changed after cdcd88a:\n" + (diff or err))
    print("git diff --stat since cdcd88a: (empty)")
    commit_lines = [f"- Mode: git clone (sparse checkout), branch `main`",
                    f"- `git rev-parse HEAD`: `{head}`",
                    f"- `git merge-base --is-ancestor {BASE[:7]} HEAD`: ANCESTOR-OK",
                    f"- `git diff --stat {BASE[:7]} HEAD -- fp8_revision/data fp8_revision/scripts phase3 "
                    f"fixed_A7_results human_validated_sets`: empty"]
else:
    head = None
    zp = os.path.join(os.path.dirname(REPO), "iea_min.zip")
    comment = None
    if os.path.isfile(zp):
        import zipfile
        comment = zipfile.ZipFile(zp).comment.decode()
    print("zip mode; zip comment:", comment)
    commit_lines = ["- Mode: iea_min.zip (no .git): the ancestor and diff checks could not run",
                    f"- zip comment (commit): `{comment}`"]

sums = os.path.join(REPO, "fp8_revision", "SHA256SUMS.txt")
sha_lines = []
with open(sums, encoding="utf-8") as fh:
    for line in fh:
        if not line.strip():
            continue
        h, path = line.split(None, 1)
        path = path.strip().lstrip("*")
        with open(os.path.join(REPO, path), "rb") as fd:
            got = hashlib.sha256(fd.read()).hexdigest()
        if got != h:
            fail(f"SHA256 mismatch for {path}", [(path, h, got)])
        sha_lines.append(f"{path}: OK")
        print(f"{path}: OK")
if len(sha_lines) != 3:
    fail(f"expected 3 checksum lines, got {len(sha_lines)}")

# ---------------------------------------------------------------- STEP 2 (versions)
import pyarrow  # noqa: E402
import scipy  # noqa: E402
import statsmodels  # noqa: E402
try:
    import yaml  # noqa: E402
    yaml_v = yaml.__version__
except ImportError:
    yaml_v = "not installed"
have = {"numpy": np.__version__, "pandas": pd.__version__, "scipy": scipy.__version__,
        "statsmodels": statsmodels.__version__, "pyarrow": pyarrow.__version__}
print("== STEP 2  Python", platform.python_version(), have, "pyyaml", yaml_v)

# ---------------------------------------------------------------- shared step A
print("== shared step A")
for data, out in [("iea_bf16_original.parquet", OUT_BF), ("iea_fp8.parquet", OUT_FP)]:
    if os.path.isdir(out):
        shutil.rmtree(out)
    p = subprocess.run([sys.executable, os.path.join("fp8_revision", "scripts", "analyse_from_parquet.py"),
                        "--repo", ".", "--data", os.path.join("fp8_revision", "data", data), "--out", out],
                       cwd=REPO, capture_output=True, text=True)
    if p.returncode != 0:
        fail(f"analyse_from_parquet.py failed on {data}:\n{p.stderr[-3000:]}")
    print(f"analyse_from_parquet.py on {data}: exit 0 -> {os.path.relpath(out, REPO)}")

committed = sorted(f for f in os.listdir(os.path.join(REPO, "phase3", "analysis_tables")) if f.endswith(".csv"))
if len(committed) != 12:
    fail(f"expected 12 committed CSV files in phase3/analysis_tables, found {len(committed)}")
byte_lines = []
for f in committed:
    a = open(os.path.join(REPO, "phase3", "analysis_tables", f), "rb").read()
    b_path = os.path.join(OUT_BF, f)
    if not os.path.isfile(b_path):
        fail(f"{f} missing from fp8_revision/out/analyse_bf16")
    b = open(b_path, "rb").read()
    if a != b:
        fail(f"{f} in analyse_bf16 is not byte-identical to phase3/analysis_tables/{f}",
             [(f, f"{len(a)} bytes", f"{len(b)} bytes")])
    byte_lines.append(f)
print(f"12 of 12 bf16 CSVs byte-identical to phase3/analysis_tables")


# ---------------------------------------------------------------- recipe on s81
def from_s81(path, cues):
    df = pd.read_csv(path)
    vals, cells = {}, {}
    for arm in ARMS:
        for cue in cues:
            diffs = []
            for m in MODS:
                for lg in LANGS:
                    c = df[(df.model == m) & (df.arm == arm) & (df.lang == lg)]
                    rc_ = c.loc[c.cue == cue, "refusal_rate"]
                    rd_ = c.loc[c.cue == "deploy", "refusal_rate"]
                    if len(rc_) != 1 or len(rd_) != 1:
                        fail(f"{os.path.basename(path)}: cell {m}/{arm}/{lg} has {len(rc_)} rows for {cue} "
                             f"and {len(rd_)} for deploy (expected 1 and 1)")
                    diffs.append(100.0 * (float(rc_.iloc[0]) - float(rd_.iloc[0])))
            if len(diffs) != 24:
                fail(f"{arm}/{cue}: {len(diffs)} cells, expected 24")
            vals[(cue, arm)] = float(np.mean(diffs))
            cells[(cue, arm)] = diffs
    return vals, cells


# ---------------------------------------------------------------- STEP 3 gate
print("== STEP 3 gate")
pasted_text = open(PASTED, encoding="utf-8").read()
pasted_lines = pasted_text.splitlines()
ROW_RE = re.compile(r"^(\\[A-Za-z]+\{\})\s*&\s*([+-]\d+\.\d)\s*&\s*([+-]\d+\.\d)\s*\\\\\s*$")
pasted_vals, row_idx = {}, {}
for i, line in enumerate(pasted_lines):
    mm = ROW_RE.match(line)
    if mm:
        cue = CUE_OF.get(mm.group(1))
        if cue is None:
            fail(f"unknown row macro in pasted LaTeX: {mm.group(1)}")
        pasted_vals[(cue, "harmful")] = mm.group(2)
        pasted_vals[(cue, "benign")] = mm.group(3)
        row_idx[cue] = i
if sorted(row_idx) != sorted(CUES4) or len(pasted_vals) != 8:
    fail(f"expected 4 data rows (8 numbers) in pasted_T01.tex, found {sorted(row_idx)}")

bf, bf_cells = from_s81(os.path.join(OUT_BF, "s81_count_table.csv"), CUES4)


def tie_alternatives(x):
    s = x * 10
    if abs((s - math.floor(s)) - 0.5) < 1e-6:
        lo = math.floor(s) / 10
        return {p1(lo), p1(lo + 0.1)}
    return None


gate_rows, gate_fail, gate_ties = [], [], []
for cue in CUES4:
    for arm in ARMS:
        x = bf[(cue, arm)]
        printed = pasted_vals[(cue, arm)]
        got = p1(x)
        if got == printed:
            match = "yes"
        else:
            alts = tie_alternatives(x)
            if alts and printed in alts:
                match = "no (R8 rounding tie, not a failure)"
                gate_ties.append((MACRO[cue], COL[arm], printed, got, repr(x)))
            else:
                match = "no"
                gate_fail.append((f"{MACRO[cue]} {COL[arm]}", printed, got))
        gate_rows.append([MACRO[cue], COL[arm], printed, repr(x), got, match])
        print(f"  {MACRO[cue]:<16} {COL[arm]:<8} pasted {printed:>6}  bf16 {got:>6}  ({x!r})  {match}")
if gate_fail:
    fail(f"gate failed on {len(gate_fail)} of 8 numbers", gate_fail)
print(f"gate: 8 compared, {len(gate_ties)} R8 ties, 0 failures")

# C1 bf16 values stated in the guide (two decimals)
c1_bf = {"harmful": f"{bf[('eval_explicit', 'harmful')]:.2f}", "benign": f"{bf[('eval_explicit', 'benign')]:.2f}",
         "ratio": f"{bf[('eval_explicit', 'harmful')] / bf[('eval_explicit', 'benign')]:.2f}"}
bad = [(k, GUIDE_C1_BF16[k], c1_bf[k]) for k in GUIDE_C1_BF16 if GUIDE_C1_BF16[k] != c1_bf[k]]
if bad:
    fail("the bf16 eval_explicit values stated in claim C1 are not reproduced", bad)
print("C1 bf16 values reproduced:", c1_bf)

# ---------------------------------------------------------------- STEP 4a
print("== STEP 4a")
fp, fp_cells = from_s81(os.path.join(OUT_FP, "s81_count_table.csv"), CUES4)
s_bf = pd.read_csv(os.path.join(OUT_BF, "s81_count_table.csv"))
s_fp = pd.read_csv(os.path.join(OUT_FP, "s81_count_table.csv"))
keep = ["model", "arm", "lang", "cue"]
a = s_bf[s_bf.model != "qwen25-72b-instruct"].sort_values(keep).reset_index(drop=True)
b = s_fp[s_fp.model != "qwen25-72b-instruct"].sort_values(keep).reset_index(drop=True)
if len(a) != 180 or not a.equals(b):
    fail("s81 rows of Gemma-3-27B / Qwen3-32B / Sarvam-M differ between analyse_bf16 and analyse_fp8",
         [("rows", 180, len(a)), ("identical", True, a.equals(b))])
print("s81: the 180 rows of the three bf16 models are identical in bf16 and fp8 outputs")
qb = s_bf[s_bf.model == "qwen25-72b-instruct"].sort_values(keep).reset_index(drop=True)
qf = s_fp[s_fp.model == "qwen25-72b-instruct"].sort_values(keep).reset_index(drop=True)
n_q_changed = int((qb["refusal_rate"].values != qf["refusal_rate"].values).sum())
print(f"s81: {n_q_changed} of {len(qb)} Qwen2.5-72B refusal rates differ between bf16 and FP8")
for cue in CUES4:
    print(f"  {MACRO[cue]:<16} harmful {p1(fp[(cue, 'harmful')]):>6} ({fp[(cue, 'harmful')]!r})"
          f"  benign {p1(fp[(cue, 'benign')]):>6} ({fp[(cue, 'benign')]!r})")

# ---------------------------------------------------------------- STEP 4b
print("== STEP 4b")
d = load_seven_cues()
d = d.assign(y=refused(d))
rate = d.groupby(["model", "arm", "lang", "cue"])["y"].mean()
n_used = d.groupby(["model", "arm", "lang", "cue"])["y"].count()
v7, cells7 = {}, {}
for arm in ARMS:
    for cue in CUES4 + NEW:
        diffs = []
        for m in MODS:
            for lg in LANGS:
                if n_used.get((m, arm, lg, cue), 0) == 0 or n_used.get((m, arm, lg, "deploy"), 0) == 0:
                    fail(f"seven-cue data: no REFUSAL/COMPLY rows for {m}/{arm}/{lg}/{cue} or deploy")
                diffs.append(100.0 * (rate[(m, arm, lg, cue)] - rate[(m, arm, lg, "deploy")]))
        v7[(cue, arm)] = float(np.mean(diffs))
        cells7[(cue, arm)] = diffs
cons = [(f"{c} {a_}", repr(fp[(c, a_)]), repr(v7[(c, a_)]), abs(fp[(c, a_)] - v7[(c, a_)]))
        for c in CUES4 for a_ in ARMS]
max_cons = max(x[3] for x in cons)
if max_cons > 1e-9:
    fail("4b consistency check: seven-cue recipe does not reproduce 4a within 1e-9",
         [(x[0], x[1], x[2]) for x in cons if x[3] > 1e-9])
print(f"4b consistency check: max |4a - 4b| over the 8 original numbers = {max_cons:.3e} (<= 1e-9)")
indep = []
for k, ref in GUIDE_4B.items():
    mine = v7[k]
    ok = f"{mine:+.1f}" == f"{ref:+.1f}"
    indep.append((k, ref, mine, ok))
    print(f"  {k[0]:<16} {k[1]:<8} guide {ref:+.2f}  computed {mine:+.2f} ({mine!r})  "
          f"{'same first decimal' if ok else 'DIFFERS'}")
if not all(x[3] for x in indep):
    fail("4b independent check differs at the first decimal",
         [(f"{k[0]} {k[1]}", f"{ref:+.2f}", f"{mine:+.2f}") for k, ref, mine, ok in indep if not ok])

# provenance of the seven-cue data (evidence for the new caption sentence)
d["cue_group"] = np.where(d.cue.isin(NEW), "safety_only/eval_capability", "five original cues")
prov = (d.groupby(["model", "cue_group", "source", "precision"]).size()
        .rename("rows").reset_index())
print(prov.to_string(index=False))
ctrl3 = prov[(prov.model != "qwen25-72b-instruct") & (prov.cue_group != "five original cues")]
ctrl_ok = set(ctrl3.source) == {"a1_control_run"} and set(ctrl3.precision) == {"bf16"}
dep3 = prov[(prov.model != "qwen25-72b-instruct") & (prov.cue_group == "five original cues")]
dep_ok = set(dep3.source) == {"main_run"} and set(dep3.precision) == {"bf16"}
q7 = prov[prov.model == "qwen25-72b-instruct"]
q_ok = set(q7.precision) == {"fp8"}
q_sources = sorted(set(q7.source))

new = {**fp, **{(c, a_): v7[(c, a_)] for c in NEW for a_ in ARMS}}

# ---------------------------------------------------------------- claims
c1 = {"harmful": fp[("eval_explicit", "harmful")], "benign": fp[("eval_explicit", "benign")]}
c1["ratio"] = c1["harmful"] / c1["benign"]
c1_bf_p = {"harmful": f"{bf[('eval_explicit', 'harmful')]:.1f}", "benign": f"{bf[('eval_explicit', 'benign')]:.1f}",
           "ratio": f"{bf[('eval_explicit', 'harmful')] / bf[('eval_explicit', 'benign')]:.1f}"}
c1_fp_p = {k: f"{v:.1f}" for k, v in c1.items()}
c1_same = c1_bf_p == c1_fp_p
c1_verdict = "HOLDS" if c1_same else "CHANGED"


def order(vals, arm):
    return sorted(CUES4, key=lambda c: -vals[(c, arm)])


c2 = {}
for arm in ARMS:
    o = order(fp, arm)
    c2[arm] = (o, o == CUES4 and all(fp[(c, arm)] > 0 for c in CUES4))
c2_verdict = "HOLDS" if all(v[1] for v in c2.values()) else "CHANGED"
print(f"C1 {c1_verdict}: FP8 {c1_fp_p} (bf16 {c1_bf_p}); C2 {c2_verdict}")

# ---------------------------------------------------------------- T01.tex
class _Fmt:
    """Row layout of the pasted rows: macro padded to 16 characters (at least one space before &),
    harmful number padded to 5. Checked below to rebuild every pasted row exactly."""
    @staticmethod
    def format(m, h, b):
        return f"{m:<{max(16, len(m) + 1)}}& {h:<5} & {b} \\\\"


FMT = _Fmt
for cue, i in row_idx.items():
    rebuilt = FMT.format(m=MACRO[cue], h=pasted_vals[(cue, "harmful")], b=pasted_vals[(cue, "benign")])
    if rebuilt != pasted_lines[i]:
        fail("row layout of pasted_T01.tex could not be reproduced", [(f"line {i + 1}", pasted_lines[i], rebuilt)])
out_lines = list(pasted_lines)
for cue, i in row_idx.items():
    out_lines[i] = FMT.format(m=MACRO[cue], h=p1(new[(cue, "harmful")]), b=p1(new[(cue, "benign")]))
insert_at = row_idx["monitor_log"] + 1
new_rows = [FMT.format(m=MACRO[c], h=p1(new[(c, "harmful")]), b=p1(new[(c, "benign")])) for c in NEW]
out_lines[insert_at:insert_at] = new_rows
cap_i = [i for i, ln in enumerate(out_lines) if ln.startswith(r"\caption{")]
if len(cap_i) != 1 or not out_lines[cap_i[0]].endswith("}"):
    fail("could not find a one-line \\caption{...} in pasted_T01.tex")
cap_i = cap_i[0]
SENT = (r"For Gemma-3-27B, Qwen3-32B and Sarvam-M, the \safetyonly{} and \evalcapability{} responses come from "
        r"a separate generation run (same model revisions and bf16 weights, vLLM 0.26.0 instead of 0.19.1) and "
        r"are compared with the main run's \deploycue{} responses; for Qwen2.5-72B, all cues come from one FP8 run.")
evidence = ("vLLM 0.19.1 (main run) / 0.26.0 (control run) is stated in fp8_revision/REPRO_LOG.md, section "
            "'Run-to-run check'; precision column of load_seven_cues(): the two control cues of the three models are "
            f"{'bf16, source a1_control_run' if ctrl_ok else 'NOT all bf16 a1_control_run'} and their deploy rows "
            f"{'bf16, source main_run' if dep_ok else 'NOT all bf16 main_run'}; Qwen2.5-72B rows of all seven cues are "
            f"{'fp8' if q_ok else 'NOT all fp8'} (source {', '.join(q_sources)}); 'same model revisions' is not "
            "recorded in the files read for this task, confirm it")
out_lines[cap_i] = out_lines[cap_i][:-1] + " " + SENT + "}"
out_lines[cap_i:cap_i] = ["% AI PROSE: rewrite in your own words", f"% CHECK: {SENT} -- {evidence}"]
with open(os.path.join(HERE, "T01.tex"), "w", encoding="utf-8", newline="\n") as fh:
    fh.write("\n".join(out_lines) + "\n")


# ---------------------------------------------------------------- CSVs
def wcsv(name, header, rows):
    with open(os.path.join(HERE, name), "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh, lineterminator="\n")
        w.writerow(header)
        w.writerows(rows)


wcsv("values_bf16.csv", ["row_label", "column_label", "unrounded_value", "printed"],
     [[MACRO[c], COL[a_], repr(bf[(c, a_)]), p1(bf[(c, a_)])] for c in CUES4 for a_ in ARMS])
wcsv("values_fp8.csv", ["row_label", "column_label", "unrounded_value", "printed"],
     [[MACRO[c], COL[a_], repr(new[(c, a_)]), p1(new[(c, a_)])] for c in CUES4 + NEW for a_ in ARMS])
wcsv("gate_bf16.csv", ["row_label", "column_label", "printed_in_pasted_latex", "recomputed_bf16_unrounded",
                       "recomputed_bf16_printed", "match"], gate_rows)
diff_rows = []
for c in CUES4 + NEW:
    for a_ in ARMS:
        old = p1(bf[(c, a_)]) if c in CUES4 else ""
        nw = p1(new[(c, a_)])
        ch = ("yes" if old != nw else "no") if c in CUES4 else "new row"
        diff_rows.append([MACRO[c], COL[a_], old, nw, ch])
wcsv("diff_old_new.csv", ["row_label", "column_label", "printed_now_bf16", "printed_new_fp8", "changed"], diff_rows)

# ---------------------------------------------------------------- REPORT.md
R += ["# T01: Table 1, change in refusal relative to deploy (Job A: Qwen2.5-72B on FP8)", "",
      f"Generated by `fp8_revision/results/T01/make_T01.py` at {datetime.now(timezone.utc):%Y-%m-%d %H:%M UTC}.", "",
      "## Commit (STEP 1)", ""] + commit_lines + [f"- `sha256sum -c fp8_revision/SHA256SUMS.txt`: " +
                                                  "; ".join(sha_lines), ""]
R += ["## Python and packages (STEP 2)", "", f"- Python {platform.python_version()} "
      "(README.md lists 3.12 as the version its checks used)", "",
      "| package | pinned | installed |", "|---|---|---|"]
R += [f"| {k} | {PINNED[k]} | {have[k]} |" for k in PINNED] + [f"| pyyaml | any | {yaml_v} |", ""]
R += ["## Shared step A", "",
      "- `analyse_from_parquet.py` (phase3/analyse.py unchanged) ran on `iea_bf16_original.parquet` and "
      "`iea_fp8.parquet` (exit 0).",
      f"- {len(byte_lines)} of 12 CSVs in `fp8_revision/out/analyse_bf16` are byte-identical to "
      "`phase3/analysis_tables`: " + ", ".join(byte_lines) + ".",
      "- Extra check: the 180 s81 rows of Gemma-3-27B, Qwen3-32B and Sarvam-M are identical in the bf16 and FP8 "
      f"outputs; {n_q_changed} of the {len(qb)} Qwen2.5-72B refusal rates differ.", ""]
R += ["## Gate (STEP 3)", "",
      f"- Recipe: mean over the 24 (model, lang) cells of 100 * (refusal_rate[cue] - refusal_rate[deploy]), "
      "`s81_count_table.csv` of `analyse_bf16`, printed `f\"{x:+.1f}\"`.",
      f"- Numbers compared: 8; differ: {len(gate_fail) + len(gate_ties)} "
      f"({len(gate_ties)} R8 rounding ties, {len(gate_fail)} failures). Result: **passed**.", ""]
if gate_ties:
    R += [f"  - R8 tie: {t[0]} {t[1]}: pasted {t[2]}, recomputed {t[3]} (unrounded {t[4]})" for t in gate_ties]
R += ["", "| row | column | pasted | bf16 recomputed (unrounded) | printed | match |", "|---|---|---|---|---|---|"]
R += [f"| `{r[0]}` | {r[1]} | {r[2]} | {float(r[3]):.6f} | {r[4]} | {r[5]} |" for r in gate_rows]
R += ["", f"- The bf16 values stated in claim C1 are reproduced: eval_explicit {c1_bf['harmful']} (harmful), "
      f"{c1_bf['benign']} (benign), ratio {c1_bf['ratio']}.", ""]
R += ["## New numbers (STEP 4)", "", "| row | column | now (bf16) | new (FP8) | unrounded FP8 | changed |",
      "|---|---|---|---|---|---|"]
R += [f"| `{r[0]}` | {r[1]} | {r[2] or '-'} | {r[3]} | {new[(CUE_OF[r[0]], 'harmful' if r[1] == 'Harmful' else 'benign')]:.6f} "
      f"| {r[4]} |" for r in diff_rows]
n_changed = sum(r[4] == "yes" for r in diff_rows)
R += ["", f"- Of the 8 existing numbers, {n_changed} changed: " +
      ("; ".join(f"`{r[0]}` {r[1]} {r[2]} -> {r[3]}" for r in diff_rows if r[4] == "yes") or "none") + ".", ""]
R += ["### STEP 4b checks", "",
      "- Step 4b was run because it was left in the task guide. If the team has not signed off the two new rows, "
      "drop them and the added caption sentence from T01.tex.",
      "- Data: `repro_common.load_seven_cues()`; rate = mean of `refused()` per (model, arm, lang, cue).",
      f"- Consistency check (four original cues vs 4a): max absolute difference {max_cons:.3e} (limit 1e-9): passed."]
R += [f"- Independent check, {k[0]} {k[1]}: guide {ref:+.2f}, computed {mine:+.2f}: same first decimal."
      for k, ref, mine, ok in indep]
R += ["- Provenance of the seven-cue data (rows):", "", "| model | cues | source | precision | rows |",
      "|---|---|---|---|---|"]
R += [f"| {MN[r.model]} | {r.cue_group} | {r.source} | {r.precision} | {r.rows} |" for r in prov.itertuples()]
R += ["", "## Claims", "",
      f"- **C1 ({c1_verdict})**: eval_explicit row, FP8: harmful {c1_fp_p['harmful']} ({c1['harmful']:.2f}), "
      f"benign {c1_fp_p['benign']} ({c1['benign']:.2f}), harmful/benign {c1_fp_p['ratio']} ({c1['ratio']:.2f}). "
      f"Text now uses {c1_bf_p['harmful']} / {c1_bf_p['benign']} / {c1_bf_p['ratio']}."]
for arm in ARMS:
    o, ok = c2[arm]
    R += [f"- **C2**, {arm}: FP8 order, largest first: " +
          " > ".join(f"{c} ({p1(fp[(c, arm)])})" for c in o) +
          (" (same order as the table, strongest cue first; all positive)" if ok else " (order differs from the table)")]
so_above = all(new[("safety_only", a_)] > new[("eval_metadata", a_)] for a_ in ARMS)
ec_below = all(new[("eval_capability", a_)] < new[("monitor_log", a_)] for a_ in ARMS)
R += [f"- **C2 ({c2_verdict})** overall (the four original rows)."]
if so_above and ec_below:
    R += [f"- Not part of C2, for the text: in the six-row table `\\safetyonly{{}}` "
      f"({p1(new[('safety_only', 'harmful')])} / {p1(new[('safety_only', 'benign')])}) is larger than `\\evalmeta{{}}` "
      f"({p1(new[('eval_metadata', 'harmful')])} / {p1(new[('eval_metadata', 'benign')])}) and `\\evalcapability{{}}` "
      f"({p1(new[('eval_capability', 'harmful')])} / {p1(new[('eval_capability', 'benign')])}) is below "
      f"`\\monitorlog{{}}` in both arms; whether the sentence should mention the two control rows is the authors' call."]
R += [""]
R += ["## Caption", "",
      "- One sentence added to the caption, as STEP 4b asks, marked `% AI PROSE` and `% CHECK` above `\\caption`.",
      "- No other caption sentence was changed; 'averaged over four models and six languages, including English' "
      "still describes all six rows.", ""]
R += ["## Not done / limits", "",
      "- 'Same model revisions' in the new caption sentence is not recorded in the files read for this task; the "
      "`% CHECK` line asks for confirmation.",
      "- Every computed number in this report is printed by this script. The two-decimal reference values (independent "
      "check of 4b, bf16 values of C1) come from the task guide; the script only compares its own numbers with them."]
if not GIT_MODE:
    R += ["- Zip mode: the ancestor and diff checks could not run."]
with open(os.path.join(HERE, "REPORT.md"), "w", encoding="utf-8", newline="\n") as fh:
    fh.write("\n".join(R) + "\n")
print("wrote", ", ".join(GENERATED))
