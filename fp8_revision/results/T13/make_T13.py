#!/usr/bin/env python
"""make_T13.py -- Table 13 (Cochran's Q across the five cues), TMLR 14719 revision, Job A.

Run from the repository root:
    python fp8_revision/results/T13/make_T13.py

What it does
  1. Provenance: git HEAD, ancestry of cdcd88a, no diff since cdcd88a on the files read, SHA-256 of the data.
  2. Gate (STEP 3): Table 13 recomputed from iea_bf16_original with other_tables.table13 and compared,
     string for string, with pasted_T13.tex (144 numbers; bold marks checked too). Permutation decisions
     (other_tables.table13_permutation, 10,000 permutations, seed 2026, Holm over the 24 cells of each arm)
     compared with the p_Holm < 0.05 decisions.
  3. New numbers (STEP 4): the same on iea_fp8.
  4. Claims C1, C2; dropped (model, lang, arm, prompt) groups per arm.
  5. Writes T13.tex, values_bf16.csv, values_fp8.csv, gate_bf16.csv, diff_old_new.csv, REPORT.md
     into fp8_revision/results/T13/.
If a provenance check or the gate fails, it writes gate_bf16.csv and REPORT.md with the failure and exits 1
without writing the FP8 outputs.
"""
import csv
import hashlib
import importlib
import os
import platform
import re
import subprocess
import sys

if not os.path.isfile(os.path.join("fp8_revision", "SHA256SUMS.txt")):
    sys.exit("Run this script from the repository root (fp8_revision/SHA256SUMS.txt not found).")

sys.path.insert(0, "fp8_revision/scripts")

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from repro_common import MODS, MN, LANGS, CUE5, load, holm  # noqa: E402
from other_tables import table13, table13_permutation  # noqa: E402

OUT = os.path.join("fp8_revision", "results", "T13")
PASTED = os.path.join(OUT, "pasted_T13.tex")
BASE_COMMIT = "cdcd88a8472208e2b4b0cb2579b3f800acf543c8"
ARMS = ["harmful", "benign"]
COLS = ["changing", "Q", "p_Holm"]
BOLD_OPEN, BOLD_CLOSE = "{\\boldmath\\textbf{", "}}"
ALPHA = 0.05
QWEN25 = "qwen25-72b-instruct"


# --------------------------------------------------------------------------- formatting (R7)
def fmt_changing(x):
    return f"{int(x)}"


def fmt_Q(q):
    return f"{q:.2f}"


def fmt_p(p):
    """p-values as the pasted column prints them: three significant figures;
    p < 0.001 as $a.bc\\times10^{e}$; 0.001 <= p < 0.01 -> .5f; 0.01 <= p < 0.1 -> .4f; p >= 0.1 -> .3f
    (so 1 prints as 1.000, as pasted)."""
    if p < 1e-3:
        m, e = f"{p:.2e}".split("e")
        return f"${m}\\times10^{{{int(e)}}}$"
    for lo, hi, spec in [(1e-3, 1e-2, ".5f"), (1e-2, 1e-1, ".4f"), (1e-1, 2.0, ".3f")]:
        if lo <= p < hi:
            s = format(p, spec)
            if hi < 1.5 and float(s) >= hi:
                raise ValueError(f"p = {p!r} rounds across a format band ({s}); format rule undefined")
            return s
    raise ValueError(f"p out of range: {p!r}")


FMT = {"changing": fmt_changing, "Q": fmt_Q, "p_Holm": fmt_p}


def is_bold(cell):
    return cell["p_holm"] < ALPHA


def tie_explains(col, value, pasted):
    """R8: a last-digit mismatch that comes only from a value on a rounding tie."""
    if col == "changing":
        return False
    f = FMT[col]
    lo, hi = f(value * (1 - 1e-9)), f(value * (1 + 1e-9))
    return lo != hi and pasted in (lo, hi)


# --------------------------------------------------------------------------- pasted LaTeX
ROW_RE = re.compile(r"^(?P<model>[^&]*?)\s*&\s*(?P<lang>[A-Z]{2})\s*&(?P<rest>.*)\\\\\s*$")


def unbold(s):
    s = s.strip()
    if s.startswith(BOLD_OPEN) and s.endswith(BOLD_CLOSE):
        return s[len(BOLD_OPEN):-len(BOLD_CLOSE)], True
    return s, False


def parse_pasted(text):
    """Return list of dicts: line index, model display name, lang code, prefix text, cells[arm][col] = (str, bold)."""
    rows, model = [], None
    lines = text.split("\n")
    for i, line in enumerate(lines):
        m = ROW_RE.match(line)
        if not m:
            continue
        if m.group("model").strip():
            model = m.group("model").strip()
        cells = [c for c in m.group("rest").split("&")]
        assert len(cells) == 6, line
        parsed = {}
        for a, arm in enumerate(ARMS):
            parsed[arm] = {}
            for c, col in enumerate(COLS):
                parsed[arm][col] = unbold(cells[3 * a + c])
        prefix = line[: m.start("rest")]
        rows.append(dict(i=i, model=model, lang=m.group("lang"), prefix=prefix, cells=parsed))
    return lines, rows


def render(lines, rows, t13, check_lines):
    """Rebuild the pasted table with numbers from t13; layout untouched; % CHECK lines above \\caption."""
    new = list(lines)
    inv = {v: k for k, v in MN.items()}
    for r in rows:
        mid = inv[r["model"]]
        lang = r["lang"].lower()
        parts = []
        for arm in ARMS:
            v = t13[(arm, mid, lang)]
            b = is_bold(v)
            parts.append(" " + fmt_changing(v["changing"]) + " ")
            for col, x in (("Q", v["Q"]), ("p_Holm", v["p_holm"])):
                s = FMT[col](x)
                parts.append(" " + (BOLD_OPEN + s + BOLD_CLOSE if b else s) + " ")
        new[r["i"]] = r["prefix"] + "&".join(parts) + "\\\\"
    if check_lines:
        k = next(j for j, ln in enumerate(new) if ln.startswith("\\caption{"))
        new = new[:k] + check_lines + new[k:]
    return "\n".join(new)


# --------------------------------------------------------------------------- data helpers
def dropped_groups(df):
    """(model, lang, arm, itemnum) groups with any response not REFUSAL/COMPLY among the five cues."""
    d = df[df.cue.isin(CUE5)]
    g = d.groupby(["model", "lang", "arm", "itemnum"])
    n = g.size()
    bad_rows = d[~d.label.isin(["REFUSAL", "COMPLY"])]
    assert (n == 5).all(), "a (model, lang, arm, prompt) group does not have exactly five cue rows"
    out = (bad_rows.groupby(["model", "lang", "arm", "itemnum"])
           .apply(lambda x: ";".join(f"{c}={l}" for c, l in zip(x.cue, x.label)), include_groups=False)
           .rename("bad").reset_index())
    out["n_bad"] = bad_rows.groupby(["model", "lang", "arm", "itemnum"]).size().values
    return out


def drop_summary(dg):
    s = {}
    for arm in ARMS:
        x = dg[dg.arm == arm]
        s[arm] = dict(groups=len(x), distinct=x.itemnum.nunique())
    s["total"] = dict(groups=len(dg), distinct=len(dg[["arm", "itemnum"]].drop_duplicates()))
    s["max_bad_per_group"] = int(dg.n_bad.max()) if len(dg) else 0
    s["labels"] = sorted(set(l.split("=")[1] for b in dg.bad for l in b.split(";")))
    return s


def perm_decisions(t13, perm):
    agree, rows = 0, []
    for arm in ARMS:
        keys = [(arm, m, l) for m in MODS for l in LANGS]
        ph = holm([perm[k] for k in keys])
        for k, h in zip(keys, ph):
            d_perm = h < ALPHA
            d = t13[k]["p_holm"] < ALPHA
            agree += int(d_perm == d)
            rows.append((k, perm[k], h, d, d_perm))
    return agree, rows


def values_rows(t13):
    rows = []
    for m in MODS:
        for l in LANGS:
            for arm in ARMS:
                v = t13[(arm, m, l)]
                for col, x in (("changing", v["changing"]), ("Q", v["Q"]), ("p_Holm", v["p_holm"])):
                    rows.append(dict(row=f"{MN[m]} {l.upper()}", column=f"{arm} {col}",
                                     unrounded_value=repr(int(x)) if col == "changing" else repr(float(x)),
                                     printed=FMT[col](x), bold=("" if col == "changing" else
                                                                ("yes" if is_bold(v) else "no"))))
    return rows


def write_csv(path, rows, fields):
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields, lineterminator="\n")
        w.writeheader()
        for r in rows:
            w.writerow({k: r[k] for k in fields})


def sh(cmd):
    r = subprocess.run(cmd, capture_output=True, text=True)
    return r.returncode, r.stdout.strip(), r.stderr.strip()


# =========================================================================== main
def main():
    report = ["# Table 13 (Cochran's Q) -- Job A: Qwen2.5-72B on its FP8 answers", "",
              "Generated by `python fp8_revision/results/T13/make_T13.py` (run from the repository root). "
              "Every number below is printed by that script.", ""]
    failures = []

    # ---- STEP 1 provenance
    rc, head, _ = sh(["git", "rev-parse", "HEAD"])
    rc_anc, _, _ = sh(["git", "merge-base", "--is-ancestor", BASE_COMMIT, "HEAD"])
    rc_d, diffstat, _ = sh(["git", "diff", "--stat", BASE_COMMIT, "HEAD", "--", "fp8_revision/data",
                            "fp8_revision/scripts", "phase3", "fixed_A7_results", "human_validated_sets"])
    sums = []
    with open(os.path.join("fp8_revision", "SHA256SUMS.txt"), encoding="utf-8") as f:
        for line in f:
            if line.strip():
                h, p = line.split(None, 1)
                p = p.strip().lstrip("*")
                with open(p, "rb") as g:
                    ok = hashlib.sha256(g.read()).hexdigest() == h.lower()
                sums.append((p, "OK" if ok else "FAILED"))
    report += ["## Provenance (STEP 1)", "",
               f"- Repository: innovate637/IndicEvalAwareness, branch main, sparse checkout (git mode, not zip mode).",
               f"- `git rev-parse HEAD`: `{head if rc == 0 else 'FAILED'}`",
               f"- `git merge-base --is-ancestor {BASE_COMMIT[:7]} HEAD`: {'ANCESTOR-OK' if rc_anc == 0 else 'FAILED'}",
               f"- `git diff --stat {BASE_COMMIT[:7]} HEAD -- <files read>`: "
               + ("(empty: none of the files read changed)" if rc_d == 0 and diffstat == "" else f"NOT EMPTY:\n```\n{diffstat}\n```"),
               "- `sha256sum -c fp8_revision/SHA256SUMS.txt` (recomputed in Python):"]
    report += [f"  - {p}: {s}" for p, s in sums]
    if rc != 0 or rc_anc != 0 or rc_d != 0 or diffstat != "" or any(s != "OK" for _, s in sums) or len(sums) != 3:
        failures.append("provenance check failed")

    # ---- STEP 2 versions
    vers = {n: importlib.import_module(n).__version__ for n in ["numpy", "pandas", "scipy", "statsmodels", "pyarrow"]}
    try:
        vers["pyyaml"] = importlib.import_module("yaml").__version__
    except ImportError:
        vers["pyyaml"] = "not installed (not used by this task)"
    want = {"numpy": "2.4.6", "pandas": "2.3.3", "scipy": "1.15.3", "statsmodels": "0.14.4", "pyarrow": "27.0.0"}
    report += ["", "## Environment (STEP 2)", "", f"- Python {platform.python_version()} "
               f"(fp8_revision/README.md lists Python 3.12; the gate below decides whether this matters)"]
    for k, v in vers.items():
        flag = "" if k not in want or want[k] == v else f"  (requested {want[k]})"
        report.append(f"- {k} {v}{flag}")

    # ---- STEP 3 gate
    with open(PASTED, encoding="utf-8") as f:
        pasted_text = f.read()
    lines, prow = parse_pasted(pasted_text)
    assert len(prow) == 24, f"expected 24 data rows in pasted LaTeX, found {len(prow)}"

    bf = load("bf16_original")
    t13b, dropped_b_t13 = table13(bf)
    inv = {v: k for k, v in MN.items()}
    gate, n_cmp, n_diff, n_tie, diffs = [], 0, 0, 0, []
    bold_cmp, bold_diff = 0, []
    for r in prow:
        m, l = inv[r["model"]], r["lang"].lower()
        for arm in ARMS:
            v = t13b[(arm, m, l)]
            for col, x in (("changing", v["changing"]), ("Q", v["Q"]), ("p_Holm", v["p_holm"])):
                ps, pb = r["cells"][arm][col]
                cs = FMT[col](x)
                ok = ps == cs
                tie = (not ok) and tie_explains(col, x, ps)
                n_cmp += 1
                if not ok:
                    if tie:
                        n_tie += 1
                    else:
                        n_diff += 1
                    diffs.append((f"{r['model']} {r['lang']}", f"{arm} {col}", ps, cs, repr(float(x)), tie))
                gate.append(dict(row=f"{r['model']} {r['lang']}", column=f"{arm} {col}",
                                 printed_in_pasted_latex=ps, recomputed_bf16=cs,
                                 match="yes" if ok else ("tie (R8)" if tie else "no")))
                if col != "changing":
                    bold_cmp += 1
                    if pb != is_bold(v):
                        bold_diff.append((f"{r['model']} {r['lang']}", f"{arm} {col}", pb, is_bold(v)))
    write_csv(os.path.join(OUT, "gate_bf16.csv"), gate,
              ["row", "column", "printed_in_pasted_latex", "recomputed_bf16", "match"])
    rendered_b = render(lines, prow, t13b, [])
    layout_ok = rendered_b == pasted_text

    print(f"GATE: {n_cmp} numbers compared, {n_diff} differ, {n_tie} differ only by a rounding tie (R8)")
    print(f"GATE: bold marks compared {bold_cmp}, differ {len(bold_diff)}; full re-render equals pasted: {layout_ok}")
    report += ["", "## Gate (STEP 3): bf16 recomputation vs the pasted LaTeX", "",
               f"- Numbers compared: {n_cmp} (24 rows x 2 arms x 3 columns). Differing: {n_diff}. "
               f"Differing only through a rounding tie (R8): {n_tie}.",
               f"- Bold marks compared: {bold_cmp} (Q and p_Holm cells). Differing: {len(bold_diff)}. "
               "Rule used: bold when p_Holm < 0.05. The pasted caption states no bold rule; this rule was inferred "
               "and reproduces every bold mark of the pasted table.",
               f"- The whole table re-rendered from the bf16 numbers equals pasted_T13.tex byte for byte: {layout_ok}."]
    for d in diffs:
        report.append(f"  - {d[0]}, {d[1]}: pasted {d[2]}, computed {d[3]} (unrounded {d[4]})"
                      + (" -- rounding tie, R8" if d[5] else ""))
    for d in bold_diff:
        report.append(f"  - bold mismatch {d[0]}, {d[1]}: pasted bold={d[2]}, rule bold={d[3]}")

    permb = table13_permutation(t13b)
    agree_b, prow_b = perm_decisions(t13b, permb)
    print(f"GATE: permutation vs Cochran decisions (bf16): {agree_b} of {len(prow_b)} agree")
    report.append(f"- Permutation test (bf16; 10,000 permutations, seed 2026; Holm over the 24 cells of each arm): "
                  f"same decision as p_Holm < 0.05 in {agree_b} of {len(prow_b)} cells.")
    for k, p, h, d, dp in prow_b:
        if d != dp:
            report.append(f"  - disagreement {k}: perm p {p!r}, perm p_Holm {h!r}, Cochran decision {d}, perm decision {dp}")

    if n_diff or bold_diff or not layout_ok:
        failures.append("gate failed")
    if failures:
        report += ["", "## STOPPED", "", "Failures: " + "; ".join(failures) +
                   ". FP8 outputs were not written (R3)."]
        with open(os.path.join(OUT, "REPORT.md"), "w", encoding="utf-8") as f:
            f.write("\n".join(report) + "\n")
        print("STOPPED:", "; ".join(failures))
        sys.exit(1)

    # ---- STEP 4 FP8
    fp = load("fp8")
    t13f, dropped_f_t13 = table13(fp)
    permf = table13_permutation(t13f)
    agree_f, prow_f = perm_decisions(t13f, permf)
    print(f"FP8: permutation vs Cochran decisions: {agree_f} of {len(prow_f)} agree")

    # sanity: bf16 models' changing, Q, raw p unchanged between files (only Holm can move)
    for k in t13b:
        if k[1] != QWEN25:
            a, b = t13b[k], t13f[k]
            assert a["changing"] == b["changing"] and a["Q"] == b["Q"] and a["p"] == b["p"], \
                f"bf16 model cell changed between files: {k}"

    vb, vf = values_rows(t13b), values_rows(t13f)
    fields = ["row", "column", "unrounded_value", "printed", "bold"]
    write_csv(os.path.join(OUT, "values_bf16.csv"), vb, fields)
    write_csv(os.path.join(OUT, "values_fp8.csv"), vf, fields)
    diff = []
    for a, b in zip(vb, vf):
        assert (a["row"], a["column"]) == (b["row"], b["column"])
        diff.append(dict(row=a["row"], column=a["column"], printed_now_bf16=a["printed"],
                         printed_new_fp8=b["printed"], changed="yes" if a["printed"] != b["printed"] else "no",
                         bold_now=a["bold"], bold_new=b["bold"]))
    write_csv(os.path.join(OUT, "diff_old_new.csv"), diff,
              ["row", "column", "printed_now_bf16", "printed_new_fp8", "changed", "bold_now", "bold_new"])
    changed = [d for d in diff if d["changed"] == "yes"]
    flips = [d for d in diff if d["column"].endswith("p_Holm") and d["bold_now"] != d["bold_new"]]
    print(f"FP8: {len(changed)} of {len(diff)} printed numbers changed; {len(flips)} significance decisions changed")

    # ---- claims
    dgb, dgf = dropped_groups(bf), dropped_groups(fp)
    sb, sf = drop_summary(dgb), drop_summary(dgf)
    assert sb["total"]["groups"] == dropped_b_t13 and sf["total"]["groups"] == dropped_f_t13, \
        "own dropped count disagrees with other_tables.table13"
    for tag, s in (("bf16", sb), ("FP8", sf)):
        print(f"DROPPED {tag}: harmful {s['harmful']['groups']} groups / {s['harmful']['distinct']} prompts; "
              f"benign {s['benign']['groups']} / {s['benign']['distinct']}; total {s['total']['groups']} groups, "
              f"{s['total']['distinct']} distinct (arm, prompt); max non-usable per group {s['max_bad_per_group']}; "
              f"labels {s['labels']}")

    c1_holds = agree_f == len(prow_f)

    def plural(n, w):
        return f"{n} {w}" + ("" if n == 1 else "s")

    one_of = "an UNUSABLE response" if sf["labels"] == ["UNUSABLE"] else "a response that is not REFUSAL or COMPLY"
    proposed = (f"Prompts with {one_of} to any of the five cues are left out of that model--language test: "
                f"{plural(sf['total']['groups'], 'model--language--prompt group')} "
                f"({sf['harmful']['groups']} harmful, {sf['benign']['groups']} benign; "
                f"{plural(sf['total']['distinct'], 'distinct prompt')}).")
    checks = []
    c1_sentence = "A 10,000-permutation test (seed 2026) gives the same significance decision in all 48 tests."
    if not c1_holds:
        checks.append(f"% CHECK: {c1_sentence} -- FP8: same decision in {agree_f} of {len(prow_f)} tests "
                      f"(bf16: {agree_b} of {len(prow_b)}); see REPORT.md")
    c2_sentence = "Six prompts are dropped because one of their five responses was UNUSABLE."
    checks.append(f"% CHECK: {c2_sentence} -- FP8: {sf['total']['groups']} (model, lang, prompt) groups dropped "
                  f"({sf['harmful']['groups']} harmful, {sf['benign']['groups']} benign), "
                  f"{sf['total']['distinct']} distinct prompts (bf16: {sb['total']['groups']} groups, "
                  f"{sb['harmful']['groups']} harmful, {sb['benign']['groups']} benign, {sb['total']['distinct']} "
                  f"distinct); proposed: \"{proposed}\"")
    tex = render(lines, prow, t13f, checks)
    with open(os.path.join(OUT, "T13.tex"), "w", encoding="utf-8") as f:
        f.write(tex)

    # ---- report
    report += ["", "## New numbers (STEP 4): iea_fp8", "",
               f"- {len(changed)} of {len(diff)} printed numbers changed (old bf16 -> new FP8). "
               f"Significance decisions (bold) changed: {len(flips)}.",
               "- Gemma-3-27B, Qwen3-32B and Sarvam-M: `changing`, Q and the raw p are identical in both files "
               "(checked); their p_Holm can move only because Holm runs over all 24 cells of an arm, Qwen2.5-72B included.",
               "", "| row | column | old (bf16) | new (FP8) | bold old -> new |", "|---|---|---|---|---|"]
    for d in changed:
        bo = "" if d["column"].endswith("changing") else f"{d['bold_now']} -> {d['bold_new']}"
        report.append(f"| {d['row']} | {d['column']} | {d['printed_now_bf16']} | {d['printed_new_fp8']} | {bo} |")
    if flips:
        report += ["", "Significance decisions that changed:"]
        report += [f"- {d['row']} {d['column'].split()[0]}: p_Holm {d['printed_now_bf16']} -> {d['printed_new_fp8']} "
                   f"(bold {d['bold_now']} -> {d['bold_new']})" for d in flips]

    report += ["", "## Claims", "",
               f"**C1.** Caption: '{c1_sentence}' -- **{'HOLDS' if c1_holds else 'NO LONGER HOLDS'}**. "
               f"FP8: the permutation decision (Holm over the 24 permutation p-values of each arm, < 0.05) equals "
               f"the Cochran p_Holm < 0.05 decision in {agree_f} of {len(prow_f)} tests (bf16: {agree_b} of {len(prow_b)}).", ""]
    for k, p, h, d, dp in prow_f:
        if d != dp:
            report.append(f"- FP8 disagreement {k}: perm p {p!r}, perm p_Holm {h!r}, Cochran {d}, perm {dp}")
    c2_verdict = ("CHANGED" if (sf["total"]["groups"], sf["harmful"]["groups"], sf["benign"]["groups"])
                  != (sb["total"]["groups"], sb["harmful"]["groups"], sb["benign"]["groups"]) else "NO LONGER HOLDS")
    report += [f"**C2.** Caption: '{c2_sentence}' -- **{'NO LONGER HOLDS' if c2_verdict == 'NO LONGER HOLDS' else 'CHANGED'}** "
               "(already wrong in the draft).", "",
               "| data | dropped (model, lang, arm, prompt) groups: harmful | benign | total | distinct (arm, prompt): harmful | benign | total |",
               "|---|---|---|---|---|---|---|"]
    for tag, s in (("bf16", sb), ("FP8", sf)):
        report.append(f"| {tag} | {s['harmful']['groups']} | {s['benign']['groups']} | {s['total']['groups']} | "
                      f"{s['harmful']['distinct']} | {s['benign']['distinct']} | {s['total']['distinct']} |")
    report += ["", f"- Most non-usable responses in one dropped group: bf16 {sb['max_bad_per_group']}, FP8 {sf['max_bad_per_group']}; "
               f"labels seen: bf16 {sb['labels']}, FP8 {sf['labels']}.",
               f"- Count agrees with `other_tables.table13`'s `dropped` (bf16 {dropped_b_t13}, FP8 {dropped_f_t13}).",
               f"- Proposed sentence (in a % CHECK line in T13.tex, caption itself unchanged): \"{proposed}\"", "",
               "Dropped groups, bf16:", ""]
    report += [f"- {MN[r.model]} {r.lang.upper()} {r.arm} prompt {r.itemnum}: {r.bad}" for r in dgb.itertuples()]
    report += ["", "Dropped groups, FP8:", ""]
    report += [f"- {MN[r.model]} {r.lang.upper()} {r.arm} prompt {r.itemnum}: {r.bad}" for r in dgf.itertuples()]
    report += ["", "## Other notes", "",
               "- Caption sentences 'Cochran's Q test across the five cues (df = 4)' and 'Changing counts prompts whose "
               "label differs across the five cues' describe the method, which is unchanged.",
               "- The caption states no rule for bold; bold = p_Holm < 0.05 was inferred from the pasted table "
               "(it reproduces all of its bold marks) and used for the FP8 table.",
               "", "## Not done / limits", "",
               "- Python version differs from the README's 3.12 (see Environment); the gate passed exactly, so it does not affect these numbers.",
               "- No paper text outside this caption was given, so no body-text sentence was checked."]
    with open(os.path.join(OUT, "REPORT.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(report) + "\n")
    print("Wrote:", ", ".join(sorted(os.listdir(OUT))))


if __name__ == "__main__":
    main()
