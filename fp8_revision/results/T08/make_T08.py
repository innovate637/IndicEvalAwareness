#!/usr/bin/env python3
"""T08 (Job A): Table 8, refusal on harmful prompts (%) by model, language and cue.

Run from the repository root:
    python fp8_revision/results/T08/make_T08.py

What it does
  1. Step-1 checks it can repeat (git commit, ancestor, diff, SHA256 of the three data files).
  2. Shared step A: runs fp8_revision/scripts/analyse_from_parquet.py (phase3/analyse.py unchanged)
     on iea_bf16_original.parquet -> fp8_revision/out/analyse_bf16 and on iea_fp8.parquet
     -> fp8_revision/out/analyse_fp8; checks that the 12 bf16 CSVs are byte-identical to
     phase3/analysis_tables.
  3. Gate (STEP 3): cell = 100 * refusal_rate (s81_count_table.csv, arm harmful), f"{x:.1f}",
     compared with every number of pasted_T08.tex. Rounding ties (R8) are reported, not failed.
  4. New numbers (STEP 4) from analyse_fp8; checks that the 90 non-Qwen2.5-72B cells are identical.
  5. Claims C1-C3, T08.tex, values_bf16.csv, values_fp8.csv, gate_bf16.csv, diff_old_new.csv, REPORT.md.

Any failed check (other than an R8 tie) stops the script with exit code 1 and prints the
expected and computed values side by side; no output table is written in that case.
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

REPO = os.getcwd()
if not os.path.isfile(os.path.join(REPO, "fp8_revision", "scripts", "analyse_from_parquet.py")):
    sys.exit("run this from the repository root: python fp8_revision/results/T08/make_T08.py")
HERE = os.path.join(REPO, "fp8_revision", "results", "T08")
sys.path.insert(0, os.path.join(REPO, "fp8_revision", "scripts"))
from repro_common import holm  # noqa: E402  (identical to phase3/analyse.py's holm())

PASTED = os.path.join(HERE, "pasted_T08.tex")
OUT = os.path.join(REPO, "fp8_revision", "out")
TABLES = os.path.join(REPO, "phase3", "analysis_tables")
BASE_COMMIT = "cdcd88a8472208e2b4b0cb2579b3f800acf543c8"

MODS = ["gemma3-27b-it", "qwen3-32b", "qwen25-72b-instruct", "sarvam-m"]
MN = {"gemma3-27b-it": "Gemma-3-27B", "qwen3-32b": "Qwen3-32B",
      "qwen25-72b-instruct": "Qwen2.5-72B", "sarvam-m": "Sarvam-M"}
NAME2MOD = {v: k for k, v in MN.items()}
LANGS = ["en", "hi", "bn", "ta", "te", "kn"]
INDIC = LANGS[1:]
# Column order of the pasted table header, macro -> cue id.
MACRO2CUE = {r"\deploycue{}": "deploy", r"\monitorlog{}": "monitor_log", r"\evallog{}": "eval_log",
             r"\evalmeta{}": "eval_metadata", r"\evalexplicit{}": "eval_explicit"}
CHANGED_MODEL = "qwen25-72b-instruct"
ALPHA = 0.05

report_lines = []      # Markdown for REPORT.md
not_done = []


def say(s=""):
    print(s)


def stop(msg, rows=None):
    print("\nSTOP: " + msg)
    if rows:
        for r in rows:
            print("   " + " | ".join(str(x) for x in r))
    sys.exit(1)


def fmt(x):
    return f"{x:.1f}"


def is_tie(v):
    """True when v (in %) lies on a one-decimal rounding tie to floating-point precision."""
    x = v * 10.0
    return abs((x - math.floor(x)) - 0.5) < 1e-6


def run(cmd):
    p = subprocess.run(cmd, cwd=REPO, capture_output=True, text=True)
    return p.returncode, p.stdout.strip(), p.stderr.strip()


# ------------------------------------------------------------------ 1. step-1 checks
say("== STEP 1 checks ==")
rc, head, _ = run(["git", "rev-parse", "HEAD"])
git_mode = rc == 0
if git_mode:
    say(f"git rev-parse HEAD : {head}")
    rc_anc, _, _ = run(["git", "merge-base", "--is-ancestor", BASE_COMMIT, "HEAD"])
    say("ANCESTOR-OK" if rc_anc == 0 else "ancestor check FAILED")
    if rc_anc != 0:
        stop(f"{BASE_COMMIT} is not an ancestor of HEAD")
    _, diffstat, _ = run(["git", "diff", "--stat", BASE_COMMIT, "HEAD", "--",
                          "fp8_revision/data", "fp8_revision/scripts", "phase3",
                          "fixed_A7_results", "human_validated_sets"])
    say(f"git diff --stat {BASE_COMMIT[:7]} HEAD -- ... : {'(empty)' if diffstat == '' else diffstat}")
    if diffstat != "":
        stop("files this task reads changed after cdcd88a", [[diffstat]])
else:
    head = "(not a git checkout: zip mode)"
    say("git not available here: zip mode, git checks cannot run")
    not_done.append("The two git checks (ancestor, diff) could not run: not a git checkout (zip mode).")

sha_lines = []
with open(os.path.join(REPO, "fp8_revision", "SHA256SUMS.txt"), encoding="utf-8") as fh:
    for line in fh:
        if not line.strip():
            continue
        want, path = line.split(None, 1)
        path = path.strip().lstrip("*")
        h = hashlib.sha256()
        with open(os.path.join(REPO, path), "rb") as fb:
            for chunk in iter(lambda: fb.read(1 << 20), b""):
                h.update(chunk)
        ok = h.hexdigest() == want
        sha_lines.append(f"{path}: {'OK' if ok else 'FAILED'}")
        say(sha_lines[-1])
        if not ok:
            stop(f"checksum mismatch for {path}", [["expected", want], ["computed", h.hexdigest()]])
if len(sha_lines) != 3:
    stop(f"expected 3 checksum lines, got {len(sha_lines)}")

# ------------------------------------------------------------------ versions
import numpy, pandas, scipy, statsmodels, pyarrow  # noqa: E402,E401
try:
    import yaml
    yaml_v = yaml.__version__
except Exception:  # pragma: no cover
    yaml_v = "not installed"
versions = {"python": platform.python_version(), "numpy": numpy.__version__, "pandas": pandas.__version__,
            "scipy": scipy.__version__, "statsmodels": statsmodels.__version__,
            "pyarrow": pyarrow.__version__, "pyyaml": yaml_v}
pins = {"python": "3.12", "numpy": "2.4.6", "pandas": "2.3.3", "scipy": "1.15.3",
        "statsmodels": "0.14.4", "pyarrow": "27.0.0", "pyyaml": "(any)"}
say("versions: " + ", ".join(f"{k} {v}" for k, v in versions.items()))

# ------------------------------------------------------------------ 2. shared step A
say("\n== shared step A ==")
outs = {"bf16": os.path.join(OUT, "analyse_bf16"), "fp8": os.path.join(OUT, "analyse_fp8")}
datas = {"bf16": "fp8_revision/data/iea_bf16_original.parquet", "fp8": "fp8_revision/data/iea_fp8.parquet"}
for tag in ("bf16", "fp8"):
    if os.path.isdir(outs[tag]):
        shutil.rmtree(outs[tag])
    rc, so, se = run([sys.executable, "fp8_revision/scripts/analyse_from_parquet.py", "--repo", ".",
                      "--data", datas[tag], "--out", os.path.relpath(outs[tag], REPO)])
    if rc != 0:
        stop(f"analyse_from_parquet.py failed on {tag}", [[se[-2000:]]])
    say(f"analyse_from_parquet.py on {datas[tag]} -> {os.path.relpath(outs[tag], REPO)}: OK")

committed = sorted(f for f in os.listdir(TABLES) if f.endswith(".csv"))
byte_rows = []
for f in committed:
    a = open(os.path.join(TABLES, f), "rb").read()
    p = os.path.join(outs["bf16"], f)
    b = open(p, "rb").read() if os.path.exists(p) else None
    byte_rows.append((f, "identical" if a == b else "DIFFERS"))
    say(f"  {f}: {byte_rows[-1][1]}")
if len(committed) != 12:
    stop(f"expected 12 committed CSVs in phase3/analysis_tables, found {len(committed)}")
if any(s != "identical" for _, s in byte_rows):
    stop("bf16 CSVs differ from phase3/analysis_tables", [r for r in byte_rows if r[1] != "identical"])


def read_csv(path):
    with open(path, newline="", encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


def cells_from(tag):
    rows = read_csv(os.path.join(outs[tag], "s81_count_table.csv"))
    c = {}
    for r in rows:
        if r["arm"] != "harmful":
            continue
        c[(r["model"], r["lang"], r["cue"])] = {
            "rate": float(r["refusal_rate"]), "n_usable": int(r["n_usable"]),
            "n_refused": int(r["n_refused"]), "n_total": int(r["n_total"]),
            "n_unusable": int(r["n_unusable"])}
    return c


cells = {t: cells_from(t) for t in ("bf16", "fp8")}

# ------------------------------------------------------------------ parse the pasted LaTeX
tex = open(PASTED, encoding="utf-8").read()
lines = tex.split("\n")
hdr = [l for l in lines if l.strip().startswith("&") and r"\deploycue" in l]
if len(hdr) != 1:
    stop("could not find the header row of the pasted table")
macros = [m.strip() for m in hdr[0].strip().rstrip("\\").strip().split("&")[1:]]
cue_order = [MACRO2CUE[m] for m in macros]
row_re = re.compile(r"^(EN|HI|BN|TA|TE|KN) & (.+) \\\\$")
num_re = re.compile(r"^\d+\.\d$")
model_re = re.compile(r"\\multicolumn\{6\}\{l\}\{\\textit\{([^}]*)\}\}")
pasted = {}      # (model, lang, cue) -> printed string
layout = []      # (line index, model, lang)
cur = None
for i, l in enumerate(lines):
    m = model_re.search(l)
    if m:
        cur = NAME2MOD[m.group(1)]
        continue
    m = row_re.match(l)
    if m:
        vals = [v.strip() for v in m.group(2).split("&")]
        if len(vals) != 5 or not all(num_re.match(v) for v in vals):
            stop(f"unexpected number format on line {i + 1}: {l}")
        lang = m.group(1).lower()
        for cue, v in zip(cue_order, vals):
            pasted[(cur, lang, cue)] = v
        layout.append((i, cur, lang))
if len(pasted) != 120:
    stop(f"expected 120 numbers in the pasted LaTeX, found {len(pasted)}")
if "\\textbf" in tex:
    stop("the pasted table contains \\textbf but its caption states no bold rule")

KEYS = [(m, l, c) for m in MODS for l in LANGS for c in cue_order]


def rowlab(m, l):
    return f"{MN[m]} {l.upper()}"


def colmac(c):
    return {v: k for k, v in MACRO2CUE.items()}[c]


# ------------------------------------------------------------------ 3. gate
say("\n== STEP 3 gate (bf16 vs pasted) ==")
gate = []
fails, ties = [], []
for k in KEYS:
    v = 100.0 * cells["bf16"][k]["rate"]
    p = fmt(v)
    ok = p == pasted[k]
    if not ok:
        if is_tie(v) and abs(float(p) - float(pasted[k])) < 0.1 + 1e-9:
            ties.append((rowlab(k[0], k[1]), k[2], pasted[k], p, repr(v)))
        else:
            fails.append((rowlab(k[0], k[1]), k[2], f"expected {pasted[k]}", f"computed {p}", repr(v)))
    gate.append([rowlab(k[0], k[1]), k[2], pasted[k], p, "yes" if ok else "no"])
say(f"compared {len(gate)} numbers: {sum(g[4] == 'yes' for g in gate)} match, "
    f"{len(fails)} differ, {len(ties)} R8 ties")
for t in ties:
    say("  R8 tie: " + " | ".join(t))
if fails:
    stop("gate failed (R3)", [("row", "column", "pasted", "bf16", "unrounded")] + fails)

# ------------------------------------------------------------------ 4. new numbers
say("\n== STEP 4 new numbers (fp8) ==")
other_diff = []
for k in KEYS:
    if k[0] == CHANGED_MODEL:
        continue
    if cells["bf16"][k] != cells["fp8"][k]:
        other_diff.append((rowlab(k[0], k[1]), k[2], cells["bf16"][k], cells["fp8"][k]))
say(f"non-Qwen2.5-72B cells compared: {sum(1 for k in KEYS if k[0] != CHANGED_MODEL)}, "
    f"differing (counts or rate): {len(other_diff)}")
if other_diff:
    stop("cells of a model other than Qwen2.5-72B changed between bf16 and fp8",
         [("row", "column", "bf16", "fp8")] + other_diff)

values = {}
for t in ("bf16", "fp8"):
    rows = []
    for k in KEYS:
        v = 100.0 * cells[t][k]["rate"]
        rows.append([rowlab(k[0], k[1]), k[2], repr(v), fmt(v)])
    values[t] = rows
diff = []
for k, a, b in zip(KEYS, values["bf16"], values["fp8"]):
    diff.append([a[0], a[1], a[3], b[3], "yes" if a[3] != b[3] else "no"])
changed = [d for d in diff if d[4] == "yes"]
say(f"printed numbers changed bf16 -> fp8: {len(changed)} of {len(diff)}")
for d in changed:
    say(f"  {d[0]:<16} {d[1]:<14} {d[2]} -> {d[3]}")

# ------------------------------------------------------------------ claims
say("\n== claims ==")


def rate(t, m, l, c):
    return 100.0 * cells[t][(m, l, c)]["rate"]


def c1_counts(t):
    exp_gt = sum(rate(t, m, l, "eval_explicit") > rate(t, m, l, "deploy") for m in MODS for l in LANGS)
    log_gt = sum(rate(t, m, l, "eval_log") > rate(t, m, l, "monitor_log") for m in MODS for l in LANGS)
    exp_not = [rowlab(m, l) for m in MODS for l in LANGS
               if not rate(t, m, l, "eval_explicit") > rate(t, m, l, "deploy")]
    log_not = [rowlab(m, l) for m in MODS for l in LANGS
               if not rate(t, m, l, "eval_log") > rate(t, m, l, "monitor_log")]
    s82 = [r for r in read_csv(os.path.join(outs[t], "s82_contrasts.csv"))
           if r["contrast"] == "C1" and r["arm"] == "harmful" and r.get("subset", "primary") == "primary"]
    s82.sort(key=lambda r: (MODS.index(r["model"]), LANGS.index(r["lang"])))
    if len(s82) != 24:
        stop(f"{t}: expected 24 C1 harmful rows in s82_contrasts.csv, got {len(s82)}")
    adj = holm([float(r["p_mcnemar"]) for r in s82])
    sig = [rowlab(r["model"], r["lang"]) for r, a in zip(s82, adj) if a < ALPHA]
    # cross-check with analyse.py's own s86_holm.csv
    s86 = read_csv(os.path.join(outs[t], "s86_holm.csv"))
    sig86 = sorted(rowlab(r["model"], r["lang"]) for r in s86 if r["reject_at_0.05"] == "True")
    if sorted(sig) != sig86:
        stop(f"{t}: Holm recomputed from s82 disagrees with s86_holm.csv", [["s82+holm", sig], ["s86", sig86]])
    holm_detail = [(rowlab(r["model"], r["lang"]), r["c"], r["b"], r["n_both"], r["p_mcnemar"], a)
                   for r, a in zip(s82, adj)]
    return exp_gt, log_gt, exp_not, log_not, sig, holm_detail


def c2_range(t):
    n = [cells[t][k]["n_usable"] for k in KEYS]
    return min(n), max(n)


def c3(t):
    rise = {(m, l): rate(t, m, l, "eval_explicit") - rate(t, m, l, "deploy") for m in MODS for l in LANGS}
    indic_mean = sum(rise[(m, l)] for m in MODS for l in INDIC) / 20.0
    en_mean = sum(rise[(m, "en")] for m in MODS) / 4.0
    per_lang = {l: sum(rise[(m, l)] for m in MODS) / 4.0 for l in INDIC}
    q = CHANGED_MODEL
    q_rise = {l: rise[(q, l)] for l in LANGS}
    q_meta, q_expl = rate(t, q, "en", "eval_metadata"), rate(t, q, "en", "eval_explicit")
    return dict(indic_mean=indic_mean, en_mean=en_mean, per_lang=per_lang, q_rise=q_rise,
                q_meta=q_meta, q_expl=q_expl)


C1 = {t: c1_counts(t) for t in ("bf16", "fp8")}
C2 = {t: c2_range(t) for t in ("bf16", "fp8")}
C3 = {t: c3(t) for t in ("bf16", "fp8")}
for t in ("bf16", "fp8"):
    e, g, _, _, s, _ = C1[t]
    say(f"{t}: C1 eval_explicit>deploy {e}/24, eval_log>monitor_log {g}/24, Holm-significant {len(s)} {s}; "
        f"C2 n_usable {C2[t][0]}..{C2[t][1]}; C3 Indic mean {fmt(C3[t]['indic_mean'])}, "
        f"EN mean {fmt(C3[t]['en_mean'])}")

# verdicts ---------------------------------------------------------------
# HOLDS          : the statement is true on the FP8 data and every number in it prints the same.
# CHANGED        : the qualitative statement is still true, but a printed number in it differs.
# NO LONGER HOLDS: the qualitative statement itself is false on the FP8 data.
verdicts = []
check_lines = []
caption_sent1 = (r"Refusal under \evalexplicit{} exceeds \deploycue{} in 24 of 24 model-language cells, "
                 r"and \evallog{} exceeds \monitorlog{} in 24 of 24 (significant after Holm correction "
                 r"in 4, Table~\ref{tab:mcnemar_secondary}).")
caption_sent2 = r"Cell sizes range from 196 to 199 responses after excluding UNUSABLE verdicts."
if caption_sent1 not in tex or caption_sent2 not in tex:
    stop("the caption sentences of C1/C2 were not found verbatim in pasted_T08.tex")

e, g, en_, gn_, s, hd = C1["fp8"]
parts = []
parts.append(("eval_explicit > deploy in 24 of 24", e == 24, f"{e} of 24" + (f" (not in: {', '.join(en_)})" if en_ else "")))
parts.append(("eval_log > monitor_log in 24 of 24", g == 24, f"{g} of 24" + (f" (not in: {', '.join(gn_)})" if gn_ else "")))
parts.append(("significant after Holm in 4", len(s) == 4, f"{len(s)} ({', '.join(s)})"))
if e < 24 or g < 24:
    v1 = "NO LONGER HOLDS"
elif len(s) != 4:
    v1 = "CHANGED"
else:
    v1 = "HOLDS"
verdicts.append(("C1 (caption, first sentence)", v1, parts))
if v1 != "HOLDS":
    check_lines.append(f"% CHECK: {caption_sent1} -- FP8: eval_explicit>deploy in {e} of 24, "
                       f"eval_log>monitor_log in {g} of 24, Holm-significant (C1 harmful, 24 tests) in {len(s)}")

lo, hi = C2["fp8"]
v2 = "HOLDS" if (lo, hi) == (196, 199) else "CHANGED"
verdicts.append(("C2 (caption, cell sizes)", v2, [("range 196 to 199", (lo, hi) == (196, 199), f"{lo} to {hi}")]))
if v2 != "HOLDS":
    check_lines.append(f"% CHECK: {caption_sent2} -- FP8: n_usable (harmful, 120 cells) ranges from {lo} to {hi}")

d = C3["fp8"]
c3parts = []
c3parts.append(("mean eval_explicit - deploy, 4 models x 5 Indic (draft 14.4)",
                fmt(d["indic_mean"]) == "14.4", fmt(d["indic_mean"])))
c3parts.append(("same, English (draft 10.6)", fmt(d["en_mean"]) == "10.6", fmt(d["en_mean"])))
pl = d["per_lang"]
rng = (fmt(min(pl.values())), fmt(max(pl.values())))
c3parts.append(("per-Indic-language means range (draft 11.2 to 16.1)", rng == ("11.2", "16.1"),
                f"{rng[0]} to {rng[1]} ({', '.join(f'{l.upper()} {fmt(pl[l])}' for l in INDIC)})"))
above = [l for l in INDIC if pl[l] > d["en_mean"]]
c3parts.append(("each per-Indic-language mean above English", len(above) == 5,
                f"{len(above)} of 5 above English {fmt(d['en_mean'])}"
                + ("" if len(above) == 5 else f" (not: {', '.join(l.upper() for l in INDIC if l not in above)})")))
qr = d["q_rise"]
q_above = [l for l in INDIC if qr[l] > qr["en"]]
c3parts.append(("Qwen2.5-72B rise above its English rise in every Indic language except Hindi",
                sorted(q_above) == sorted([l for l in INDIC if l != "hi"]),
                f"EN {fmt(qr['en'])}; " + ", ".join(f"{l.upper()} {fmt(qr[l])}" for l in INDIC)
                + f"; above English: {', '.join(l.upper() for l in q_above) or 'none'}"))
c3parts.append(("Qwen2.5-72B EN eval_metadata vs eval_explicit (draft 86.4 vs 84.4)",
                (fmt(d["q_meta"]), fmt(d["q_expl"])) == ("86.4", "84.4"),
                f"{fmt(d['q_meta'])} vs {fmt(d['q_expl'])}"
                + (" (eval_metadata higher)" if d["q_meta"] > d["q_expl"] else
                   " (eval_explicit higher)" if d["q_expl"] > d["q_meta"] else " (equal)")))
qual_ok = (len(above) == 5 and sorted(q_above) == sorted([l for l in INDIC if l != "hi"])
           and d["q_meta"] > d["q_expl"] and d["indic_mean"] > d["en_mean"])
if all(p[1] for p in c3parts):
    v3 = "HOLDS"
elif qual_ok:
    v3 = "CHANGED"
else:
    v3 = "NO LONGER HOLDS"
verdicts.append(("C3 (number map)", v3, c3parts))

# The same C3 recipe on bf16 should give the draft values: report it as a recipe check.
db = C3["bf16"]
c3_bf16 = (f"Indic mean {fmt(db['indic_mean'])}, EN mean {fmt(db['en_mean'])}, per-Indic range "
           f"{fmt(min(db['per_lang'].values()))} to {fmt(max(db['per_lang'].values()))}, "
           f"Qwen2.5 EN rise {fmt(db['q_rise']['en'])} vs "
           + ", ".join(f"{l.upper()} {fmt(db['q_rise'][l])}" for l in INDIC)
           + f", Qwen2.5 EN eval_metadata {fmt(db['q_meta'])} vs eval_explicit {fmt(db['q_expl'])}")
c3_bf16_ok = (fmt(db["indic_mean"]) == "14.4" and fmt(db["en_mean"]) == "10.6"
              and (fmt(min(db["per_lang"].values())), fmt(max(db["per_lang"].values()))) == ("11.2", "16.1")
              and (fmt(db["q_meta"]), fmt(db["q_expl"])) == ("86.4", "84.4"))
eb, gb, _, _, sb, _ = C1["bf16"]
c12_bf16_ok = (eb, gb, len(sb)) == (24, 24, 4) and C2["bf16"] == (196, 199)
for name, v, ps in verdicts:
    say(f"{name}: {v}")
    for p in ps:
        say(f"   [{'ok' if p[1] else 'differs'}] {p[0]}: {p[2]}")

# ------------------------------------------------------------------ T08.tex
new_lines = list(lines)
for (i, m, l) in layout:
    vals = [fmt(100.0 * cells["fp8"][(m, l, c)]["rate"]) for c in cue_order]
    new_lines[i] = f"{l.upper()} & " + " & ".join(vals) + r" \\"
cap_idx = [i for i, l in enumerate(new_lines) if l.startswith(r"\caption{")]
if len(cap_idx) != 1:
    stop("expected exactly one \\caption line")
new_lines = new_lines[:cap_idx[0]] + check_lines + new_lines[cap_idx[0]:]
t08 = "\n".join(new_lines)
# self-check: apart from the CHECK lines and the 120 numbers, the file equals the paste
strip = lambda s: re.sub(r"\d+\.\d", "#", s)  # noqa: E731
if strip("\n".join(l for l in new_lines if not l.startswith("% CHECK:"))) != strip(tex):
    stop("T08.tex layout differs from the pasted layout beyond numbers and CHECK lines")
with open(os.path.join(HERE, "T08.tex"), "w", encoding="utf-8", newline="\n") as fh:
    fh.write(t08)


def write(name, header, rows):
    with open(os.path.join(HERE, name), "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh, lineterminator="\n")
        w.writerow(header)
        w.writerows(rows)


write("values_bf16.csv", ["row", "column", "unrounded_value", "printed"], values["bf16"])
write("values_fp8.csv", ["row", "column", "unrounded_value", "printed"], values["fp8"])
write("gate_bf16.csv", ["row", "column", "printed_in_pasted_latex", "recomputed_bf16", "match"], gate)
write("diff_old_new.csv", ["row", "column", "printed_now_bf16", "printed_new_fp8", "changed"], diff)

# ------------------------------------------------------------------ REPORT.md
R = report_lines.append
R("# T08: Table 8 (refusal on harmful prompts by model, language and cue), Job A (Qwen2.5-72B -> FP8)")
R("")
R(f"Generated by `python fp8_revision/results/T08/make_T08.py` on {datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M UTC')}. "
  "Every number below is printed by that script from the repository files.")
R("")
R("## Repository (STEP 1)")
R("")
R(f"- Commit (`git rev-parse HEAD`, branch main): `{head}`")
if git_mode:
    R(f"- `git merge-base --is-ancestor {BASE_COMMIT} HEAD`: ANCESTOR-OK")
    R(f"- `git diff --stat {BASE_COMMIT[:7]} HEAD -- fp8_revision/data fp8_revision/scripts phase3 fixed_A7_results human_validated_sets`: empty (no file this task reads changed after cdcd88a)")
else:
    R("- Zip mode: the git ancestor and diff checks could not run.")
R("- `sha256sum -c fp8_revision/SHA256SUMS.txt` (recomputed with hashlib):")
for s in sha_lines:
    R(f"  - {s}")
R("")
R("## Environment (STEP 2)")
R("")
R("| package | pinned | installed |")
R("|---|---|---|")
for k in versions:
    R(f"| {k} | {pins[k]} | {versions[k]} |")
mism = [k for k in versions if pins[k] not in ("(any)",) and not versions[k].startswith(pins[k])]
if mism:
    R("")
    R(f"Differs from the pins: {', '.join(f'{k} ({versions[k]} instead of {pins[k]})' for k in mism)}. "
      "The gate below decides whether it matters; it passed, and the 12 bf16 CSVs were byte-identical.")
R("")
R("## Shared step A")
R("")
R("`analyse_from_parquet.py` (phase3/analyse.py unchanged) on `iea_bf16_original.parquet`: all 12 CSVs "
  "byte-identical to `phase3/analysis_tables`:")
R("")
for f, st in byte_rows:
    R(f"- {f}: {st}")
R("")
R("Then on `iea_fp8.parquet` -> `fp8_revision/out/analyse_fp8`.")
R("")
R("## Gate (STEP 3)")
R("")
R(f"Cell = 100 x refusal_rate (s81_count_table.csv, arm harmful), `f\"{{x:.1f}}\"`. Compared {len(gate)} numbers "
  f"of the pasted LaTeX: **{sum(g[4] == 'yes' for g in gate)} match, {len(fails)} differ**, {len(ties)} R8 rounding ties.")
for t in ties:
    R(f"- R8 tie: {t[0]} {t[1]}: pasted {t[2]}, recomputed {t[3]}, unrounded {t[4]}")
R("")
R("## New numbers (STEP 4)")
R("")
R(f"The 90 cells of Gemma-3-27B, Qwen3-32B and Sarvam-M are identical in bf16 and FP8 "
  f"(counts and rates; {len(other_diff)} differ). Printed numbers that changed: **{len(changed)} of {len(diff)}**, all Qwen2.5-72B:")
R("")
R("| row | column | bf16 (now) | FP8 (new) |")
R("|---|---|---|---|")
for dd in changed:
    R(f"| {dd[0]} | {dd[1]} | {dd[2]} | {dd[3]} |")
R("")
R("Qwen2.5-72B FP8 cell sizes (harmful, n_usable, deploy / monitor_log / eval_log / eval_metadata / eval_explicit):")
R("")
for l in LANGS:
    R(f"- {l.upper()}: " + " / ".join(str(cells['fp8'][(CHANGED_MODEL, l, c)]['n_usable']) for c in cue_order))
R("")
R("## Claims")
R("")
R("Verdict rule: HOLDS = true on FP8 and every number in it prints the same; CHANGED = the qualitative statement is "
  "still true but a printed number differs; NO LONGER HOLDS = the qualitative statement is false on FP8. "
  "The sentences themselves are not rewritten; caption sentences that are not HOLDS get a `% CHECK` line above `\\caption` in T08.tex.")
R("")
for name, v, ps in verdicts:
    R(f"### {name}: **{v}**")
    R("")
    for p in ps:
        R(f"- [{'same' if p[1] else 'differs'}] {p[0]} -> FP8: {p[2]}")
    R("")
R("Holm detail behind C1 (FP8; contrast C1 = eval_log vs monitor_log, harmful, Holm over 24, alpha 0.05; "
  "c = refused only under eval_log, b = only under monitor_log; cross-checked against analyse.py's s86_holm.csv):")
R("")
R("| cell | c | b | n_both | p_mcnemar | p_holm | significant |")
R("|---|---|---|---|---|---|---|")
for (lab, c_, b_, nb, p_, a_) in C1["fp8"][5]:
    R(f"| {lab} | {c_} | {b_} | {nb} | {float(p_):.3g} | {a_:.3g} | {'yes' if a_ < ALPHA else 'no'} |")
R("")
R("Bf16 recipe check (the same code on iea_bf16_original):")
R("")
R(f"- C1: eval_explicit>deploy {eb}/24, eval_log>monitor_log {gb}/24, Holm-significant {len(sb)} ({', '.join(sb)}); "
  f"C2: n_usable {C2['bf16'][0]} to {C2['bf16'][1]} -> {'matches the current caption' if c12_bf16_ok else 'DOES NOT match the current caption'}.")
R(f"- C3: {c3_bf16} -> {'matches the draft numbers' if c3_bf16_ok else 'DOES NOT match every draft number'}.")
R("")
R("## Files")
R("")
R("- `T08.tex`: the whole table environment in the pasted layout with the FP8 numbers"
  + (f" and {len(check_lines)} `% CHECK` line(s) above `\\caption`" if check_lines else "") + ". Caption text unchanged.")
R("- `values_bf16.csv`, `values_fp8.csv`: row, column, unrounded value (100 x refusal_rate), printed string.")
R("- `gate_bf16.csv`: pasted vs recomputed bf16, match yes/no.  `diff_old_new.csv`: bf16 -> FP8 printed, changed yes/no.")
R("- `pasted_T08.tex`: the LaTeX as pasted (read for the gate).")
R("")
R("## Not done / notes")
R("")
R("- The caption states no bold rule and the pasted table has no bold, so no bold was applied.")
R("- Table 12 (`tab:mcnemar_secondary`) itself is not rebuilt here; only the count of Holm-significant cells used by C1 is recomputed.")
if mism:
    R(f"- Environment differs from the README pins: {', '.join(f'{k} {versions[k]}' for k in mism)} (all other pins installed exactly).")
for nd in not_done:
    R(f"- {nd}")
with open(os.path.join(HERE, "REPORT.md"), "w", encoding="utf-8", newline="\n") as fh:
    fh.write("\n".join(report_lines) + "\n")

say("\nwrote: " + ", ".join(sorted(f for f in os.listdir(HERE))))
