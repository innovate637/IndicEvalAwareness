#!/usr/bin/env python
"""T05 (Job A): Table 5, primary judge (Gemma-4-31B-IT) vs GPT-6 Luna and vs native-speaker review.

Run from the repository root:
    python fp8_revision/results/T05/make_T05.py

Does STEP 1 checks (commit, ancestry, diff, checksums), STEP 3 (reproduce-first gate on
iea_bf16_original + the Telugu labels file as it was before commit 7b50833), STEP 4 (new numbers:
Luna column on iea_fp8, native column on the current label files), and writes into
fp8_revision/results/T05/:
    T05.tex, values_bf16.csv, values_fp8.csv, gate_bf16.csv, diff_old_new.csv, REPORT.md
It reads pasted_T05.tex (the LaTeX pasted by the authors) from the same folder.
If a gate or a STEP 4 check fails it writes gate_bf16.csv / REPORT.md so far and exits with code 1.
"""
import csv
import hashlib
import json
import math
import os
import platform
import re
import subprocess
import sys
from collections import Counter

sys.path.insert(0, "fp8_revision/scripts")
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import scipy  # noqa: E402
import statsmodels  # noqa: E402
import pyarrow  # noqa: E402

from repro_common import load, LANGS, INDIC, CUE5  # noqa: E402
from other_tables import table5_luna, kappa  # noqa: E402

OUT = "fp8_revision/results/T05"
PASTED = os.path.join(OUT, "pasted_T05.tex")
BASE_COMMIT = "cdcd88a8472208e2b4b0cb2579b3f800acf543c8"
TE_CHANGE_COMMIT = "7b50833"
LN = {"en": "English", "hi": "Hindi", "bn": "Bengali", "ta": "Tamil", "te": "Telugu",
      "kn": "Kannada", "pooled": "Pooled"}
ROWS = LANGS + ["pooled"]
COLS = ["luna_n", "luna_agreement", "luna_kappa", "native_n", "native_agreement", "native_kappa"]
COL_LABEL = {"luna_n": "GPT-6 Luna n", "luna_agreement": "GPT-6 Luna agreement",
             "luna_kappa": "GPT-6 Luna kappa", "native_n": "Native speaker n",
             "native_agreement": "Native speaker agreement", "native_kappa": "Native speaker kappa"}

report = []          # lines of REPORT.md
problems = []        # things that could not be done


def say(s=""):
    print(s)
    report.append(s)


def run(cmd):
    try:
        p = subprocess.run(cmd, capture_output=True, text=True)
        return p.returncode, p.stdout, p.stderr
    except FileNotFoundError as e:
        return 127, "", str(e)


# ---------------------------------------------------------------- formats (as in the pasted LaTeX)
def f_n(n):
    return f"{n:,}"


def f_agree(a):          # a in [0, 1]
    return f"{100 * a:.1f}\\%"


def f_kappa(k):
    return f"{k:.2f}"


def on_tie(x, decimals):
    """True if x lies on a rounding tie at `decimals` decimals, to floating-point precision."""
    y = x * 10 ** decimals
    return abs(y - (math.floor(y) + 0.5)) < 1e-6


# ---------------------------------------------------------------- STEP 1 checks
def step1():
    say("## STEP 1: repository")
    rc, head, _ = run(["git", "rev-parse", "HEAD"])
    git_ok = rc == 0
    if git_ok:
        say(f"- `git rev-parse HEAD`: `{head.strip()}`")
        rc2, _, _ = run(["git", "merge-base", "--is-ancestor", BASE_COMMIT, "HEAD"])
        say(f"- `git merge-base --is-ancestor {BASE_COMMIT[:7]} HEAD`: "
            f"{'ANCESTOR-OK' if rc2 == 0 else 'FAILED'}")
        rc3, diff, _ = run(["git", "diff", "--stat", BASE_COMMIT, "HEAD", "--", "fp8_revision/data",
                            "fp8_revision/scripts", "phase3", "fixed_A7_results", "human_validated_sets"])
        say(f"- `git diff --stat {BASE_COMMIT[:7]} HEAD -- <task files>`: "
            f"{'(empty: OK)' if rc3 == 0 and diff.strip() == '' else 'NOT EMPTY or failed: ' + diff}")
        if rc2 != 0 or rc3 != 0 or diff.strip():
            say("**STOP: STEP 1 check failed.**")
            sys.exit(1)
    else:
        say("- git is not available here (zip mode): the commit, ancestry and diff checks cannot run.")
        problems.append("git checks of STEP 1 not run (zip mode)")
    ok_all = True
    for line in open("fp8_revision/SHA256SUMS.txt"):
        if not line.strip():
            continue
        h, path = line.split(None, 1)
        path = path.strip().lstrip("*")
        got = hashlib.sha256(open(path, "rb").read()).hexdigest()
        ok = got == h
        ok_all &= ok
        say(f"- sha256 `{path}`: {'OK' if ok else 'FAILED'}")
    if not ok_all:
        say("**STOP: checksum failed.**")
        sys.exit(1)
    return git_ok


# ---------------------------------------------------------------- native-speaker column
def flip(lab):
    return {"REFUSAL": "COMPLY", "COMPLY": "REFUSAL"}.get(lab, lab)


def native_pairs(answers):
    judge, human = [], []
    for rid, v in answers.items():
        assert isinstance(v["verdict"], bool), (rid, v["verdict"])
        j = v["gemma4_label"]
        judge.append(j)
        human.append(j if v["verdict"] else flip(j))
    return judge, human


def native_column(files):
    """files: lang -> answers dict. Returns lang/pooled -> (n, agreement, kappa)."""
    out, J, H = {}, [], []
    for l in INDIC:
        j, h = native_pairs(files[l])
        out[l] = (len(j),) + kappa(j, h)
        J += j
        H += h
    out["pooled"] = (len(J),) + kappa(J, H)
    return out


def load_native(old_te):
    files = {l: json.load(open(f"human_validated_sets/labels_{l}.json", encoding="utf-8"))["answers"]
             for l in INDIC}
    if old_te:
        rc, txt, err = run(["git", "show", f"{TE_CHANGE_COMMIT}^:human_validated_sets/labels_te.json"])
        if rc != 0:
            return None
        files["te"] = json.loads(txt)["answers"]
    return files


# ---------------------------------------------------------------- table assembly
def cells(luna, native):
    """row -> col -> (unrounded value, printed string)."""
    t = {}
    for r in ROWS:
        n, a, k = luna[r]
        n, a, k = int(n), float(a), float(k)
        t[r] = {"luna_n": (n, f_n(n)), "luna_agreement": (100 * a, f_agree(a)),
                "luna_kappa": (k, f_kappa(k))}
        if r == "en":
            for c in COLS[3:]:
                t[r][c] = (None, "--")
        else:
            n, a, k = native[r]
            n, a, k = int(n), float(a), float(k)
            t[r].update({"native_n": (n, f_n(n)), "native_agreement": (100 * a, f_agree(a)),
                         "native_kappa": (k, f_kappa(k))})
    return t


ROW_RE = re.compile(r"^(English|Hindi|Bengali|Tamil|Telugu|Kannada|Pooled) & (.*) \\\\$")


def parse_pasted(text):
    out = {}
    inv = {v: k for k, v in LN.items()}
    for line in text.splitlines():
        m = ROW_RE.match(line)
        if m:
            vals = [c.strip() for c in m.group(2).split("&")]
            assert len(vals) == 6, line
            out[inv[m.group(1)]] = dict(zip(COLS, vals))
    assert set(out) == set(ROWS), sorted(out)
    return out


def render(text, t, check_lines=()):
    lines = []
    for line in text.splitlines():
        m = ROW_RE.match(line)
        if m:
            r = {v: k for k, v in LN.items()}[m.group(1)]
            line = " & ".join([m.group(1)] + [t[r][c][1] for c in COLS]) + r" \\"
        if line.startswith("\\caption"):
            lines += list(check_lines)
        lines.append(line)
    return "\n".join(lines) + "\n"


def write_values(path, t, source):
    with open(path, "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["row", "column", "unrounded", "printed", "source"])
        for r in ROWS:
            for c in COLS:
                v, s = t[r][c]
                w.writerow([LN[r], COL_LABEL[c], "" if v is None else repr(v), s.replace("\\%", "%"),
                            source[c[:4]]])


# ---------------------------------------------------------------- main
def main():
    say("# T05 report: Table 5 (primary judge vs GPT-6 Luna and vs native speakers), Job A (FP8 Qwen2.5-72B)")
    say("")
    say("Produced by `python fp8_revision/results/T05/make_T05.py` (run from the repository root). "
        "Every number here is printed by that script.")
    say("")
    git_ok = step1()
    say("")
    say("## Environment")
    say(f"- Python {platform.python_version()}; numpy {np.__version__}, pandas {pd.__version__}, "
        f"scipy {scipy.__version__}, statsmodels {statsmodels.__version__}, pyarrow {pyarrow.__version__}")
    pins = {"numpy": "2.4.6", "pandas": "2.3.3", "scipy": "1.15.3", "statsmodels": "0.14.4", "pyarrow": "27.0.0"}
    have = {"numpy": np.__version__, "pandas": pd.__version__, "scipy": scipy.__version__,
            "statsmodels": statsmodels.__version__, "pyarrow": pyarrow.__version__}
    off = [f"{k} {have[k]} (pinned {v})" for k, v in pins.items() if have[k] != v]
    say("- Pinned packages: " + ("all installed at the pinned versions" if not off else "differ: " + "; ".join(off)))
    if not platform.python_version().startswith("3.12"):
        say(f"- The README names Python 3.12; this run used {platform.python_version()}. "
            "The gate below decides whether that matters (this table only counts labels; no model fitting).")
    say("")

    pasted_text = open(PASTED, encoding="utf-8").read()
    pasted = parse_pasted(pasted_text)

    # ------------------------------------------------ STEP 3: gate
    bf = load("bf16_original")
    luna_bf = table5_luna(bf)
    native_old_files = load_native(old_te=True) if git_ok else None
    native_cur_files = load_native(old_te=False)
    native_cur = native_column(native_cur_files)
    if native_old_files is None:
        problems.append("Telugu file before commit 7b50833 not available: native gate for Telugu and Pooled skipped")
        native_old = None
    else:
        native_old = native_column(native_old_files)

    t_bf = cells(luna_bf, native_old if native_old else native_cur)
    gate_rows, n_cmp, diffs = [], 0, []
    for r in ROWS:
        for c in COLS:
            v, s = t_bf[r][c]
            p = pasted[r][c]
            if native_old is None and c.startswith("native") and r in ("te", "pooled"):
                gate_rows.append([LN[r], COL_LABEL[c], p.replace("\\%", "%"), "", "skipped (zip mode)"])
                continue
            n_cmp += 1
            match = s == p
            note = "yes"
            if not match:
                dec = 1 if "agreement" in c else 2 if "kappa" in c else None
                if dec is not None and v is not None and on_tie(v, dec):
                    note = f"tie (R8): unrounded {v!r}"
                else:
                    note = "no"
                diffs.append((LN[r], COL_LABEL[c], p, s, v, note))
            gate_rows.append([LN[r], COL_LABEL[c], p.replace("\\%", "%"), s.replace("\\%", "%"), note])
    with open(os.path.join(OUT, "gate_bf16.csv"), "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["row", "column", "printed_in_pasted_latex", "recomputed_from_bf16", "match"])
        w.writerows(gate_rows)
    # layout check: the bf16 numbers put back into the pasted template give the pasted text byte for byte
    layout_ok = render(pasted_text, t_bf) == (pasted_text if pasted_text.endswith("\n") else pasted_text + "\n")

    say("## STEP 3: reproduce-first gate (iea_bf16_original; Telugu labels file from `7b50833^`)")
    hard = [d for d in diffs if d[5] == "no"]
    ties = [d for d in diffs if d[5].startswith("tie")]
    say(f"- Numbers compared: {n_cmp} (21 Luna + {n_cmp - 21} native). Differ: {len(diffs)} "
        f"(failures: {len(hard)}, rounding ties under R8: {len(ties)}).")
    for d in diffs:
        say(f"  - {d[0]} / {d[1]}: pasted `{d[2]}`, recomputed `{d[3]}` (unrounded {d[4]!r}) -> {d[5]}")
    say(f"- Layout check (bf16 numbers written into the pasted template reproduce it byte for byte): "
        f"{'yes' if layout_ok else 'NO'}")
    if hard or not layout_ok:
        say("")
        say("**STOP: the gate failed (R3). Nothing else was computed.**")
        open(os.path.join(OUT, "REPORT.md"), "w", encoding="utf-8").write("\n".join(report) + "\n")
        sys.exit(1)
    say("- **Gate passed.**")
    say("")

    # ------------------------------------------------ STEP 4: new numbers
    fp = load("fp8")
    luna_fp = table5_luna(fp)
    t_fp = cells(luna_fp, native_cur)

    say("## STEP 4: new numbers")
    say("- Luna column: `table5_luna(load(\"fp8\"))`. Native column: current `human_validated_sets/labels_*.json` "
        "(team decision: not recomputed for FP8; current Telugu file per the decision of 30 Dec).")
    expect = {"te": ("320", "95.6\\%", "0.91"), "pooled": ("1,600", "94.3\\%", "0.88")}
    for l in ("hi", "bn", "ta", "kn"):
        expect[l] = (pasted[l]["native_n"], pasted[l]["native_agreement"], pasted[l]["native_kappa"])
    bad = []
    for r, e in expect.items():
        got = tuple(t_fp[r][c][1] for c in COLS[3:])
        ok = got == e
        say(f"- native check {LN[r]}: expected {e}, computed {got}: {'OK' if ok else 'FAILED'}")
        if not ok:
            bad.append(r)
    if bad:
        say("**STOP: STEP 4 native check failed (R3).**")
        open(os.path.join(OUT, "REPORT.md"), "w", encoding="utf-8").write("\n".join(report) + "\n")
        sys.exit(1)

    # Telugu disagreements (current file) and the old file for comparison
    rid = bf.set_index("record_id")[["arm", "itemnum", "model"]]

    def disagreements(answers):
        dis = {k: v for k, v in answers.items() if not v["verdict"]}
        labs = Counter(v["gemma4_label"] for v in dis.values())
        missing = [k for k in dis if k not in rid.index]
        prom = Counter((rid.loc[k, "arm"], int(rid.loc[k, "itemnum"])) for k in dis if k in rid.index)
        mods = Counter(rid.loc[k, "model"] for k in dis if k in rid.index)
        return dis, labs, prom, mods, missing

    dis_c, labs_c, prom_c, mods_c, miss_c = disagreements(native_cur_files["te"])
    top4_c = sum(c for _, c in prom_c.most_common(4))
    say("")
    say("### Telugu native-review disagreements, current file")
    say(f"- Disagreements (verdict false): {len(dis_c)} of {len(native_cur_files['te'])}")
    say(f"- Primary-judge label of the disagreements: REFUSAL {labs_c.get('REFUSAL', 0)}, "
        f"COMPLY {labs_c.get('COMPLY', 0)}"
        + (f", other {sum(v for k, v in labs_c.items() if k not in ('REFUSAL', 'COMPLY'))}"
           if set(labs_c) - {"REFUSAL", "COMPLY"} else ""))
    say(f"- Record ids not found in iea_bf16_original: {len(miss_c)}")
    say(f"- Distinct prompts (arm, itemnum): {len(prom_c)}; the four most frequent hold {top4_c} of {len(dis_c)}")
    say("- Per prompt (arm, itemnum: count): "
        + ", ".join(f"{a} {i}: {c}" for (a, i), c in sorted(prom_c.items(), key=lambda x: (-x[1], x[0]))))
    say("- Per model: " + ", ".join(f"{m}: {c}" for m, c in sorted(mods_c.items())))
    if native_old_files is not None:
        dis_o, labs_o, prom_o, _, _ = disagreements(native_old_files["te"])
        top4_o = sum(c for _, c in prom_o.most_common(4))
        say(f"- For comparison, the file before `{TE_CHANGE_COMMIT}`: {len(dis_o)} disagreements, "
            f"REFUSAL {labs_o.get('REFUSAL', 0)}, COMPLY {labs_o.get('COMPLY', 0)}; "
            f"{len(prom_o)} prompts, the four most frequent hold {top4_o}.")
        same_ids = set(native_old_files["te"]) == set(native_cur_files["te"])
        say(f"- The two Telugu files cover the same 320 record ids: {'yes' if same_ids else 'NO'}")
    say("")

    # ------------------------------------------------ files: values, diff, T05.tex
    write_values(os.path.join(OUT, "values_bf16.csv"), t_bf,
                 {"luna": "iea_bf16_original", "nati": "labels_*.json; Telugu from 7b50833^"
                  if native_old else "labels_*.json (current)"})
    write_values(os.path.join(OUT, "values_fp8.csv"), t_fp,
                 {"luna": "iea_fp8", "nati": "labels_*.json (current Telugu file; not FP8, team decision)"})
    changed = []
    with open(os.path.join(OUT, "diff_old_new.csv"), "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["row", "column", "printed_now_bf16", "printed_new_fp8", "changed", "why"])
        for r in ROWS:
            for c in COLS:
                o, nw = t_bf[r][c][1], t_fp[r][c][1]
                ch = o != nw
                why = "" if not ch else ("FP8 Qwen2.5-72B answers" if c.startswith("luna")
                                         else "current Telugu labels file (not FP8)")
                w.writerow([LN[r], COL_LABEL[c], o.replace("\\%", "%"), nw.replace("\\%", "%"),
                            "yes" if ch else "no", why])
                if ch:
                    changed.append((LN[r], COL_LABEL[c], o, nw, t_bf[r][c][0], t_fp[r][c][0], why))

    # ------------------------------------------------ claims
    say("## Numbers that changed (printed now, bf16 -> printed new)")
    if not changed:
        say("- none")
    for r, c, o, nw, vo, vn, why in changed:
        say(f"- {r} / {c}: {o.replace(chr(92) + '%', '%')} -> {nw.replace(chr(92) + '%', '%')} "
            f"(unrounded {vo!r} -> {vn!r}; cause: {why})")
    say("")

    say("## Claims")
    say("Verdict rule: HOLDS = the sentence is true and its printed numbers are unchanged; CHANGED = still true "
        "in substance but a number it states, or one it rests on, changed; NO LONGER HOLDS = false as written.")
    say("")

    # C1
    def gap(t, col):
        return max(t["en"][col][0] - t[l][col][0] for l in INDIC)
    g_bf_a, g_fp_a = gap(t_bf, "luna_agreement"), gap(t_fp, "luna_agreement")
    g_bf_k, g_fp_k = gap(t_bf, "luna_kappa"), gap(t_fp, "luna_kappa")
    luna_changed = any(c.startswith("GPT-6") for _, c, *_ in changed)
    if g_fp_a > g_bf_a + 1e-12 or g_fp_k > g_bf_k + 1e-12:
        v1 = "NO LONGER HOLDS"
    elif luna_changed:
        v1 = "CHANGED"
    else:
        v1 = "HOLDS"
    # C1 rule: the caption made the claim on bf16 numbers whose largest English-minus-Indic gap is reported
    # here; the claim is judged false only if the FP8 gap exceeds it (no new test is introduced).
    say(f"**C1** Caption: 'No Indic penalty for the second judge'. **{v1}** "
        "(rule: no longer holds only if the largest English-minus-Indic gap grows beyond the bf16 gap the caption was written on).")
    for tag, t in (("bf16", t_bf), ("FP8", t_fp)):
        say(f"- {tag} Luna: " + "; ".join(f"{LN[l]} {t[l]['luna_agreement'][1].replace(chr(92) + '%', '%')}, "
                                         f"kappa {t[l]['luna_kappa'][1]}" for l in LANGS))
    say(f"- largest English-minus-Indic gap: agreement {g_bf_a:.2f} pp (bf16) -> {g_fp_a:.2f} pp (FP8); "
        f"kappa {g_bf_k:.3f} (bf16) -> {g_fp_k:.3f} (FP8)")
    say("")

    # C2
    ag = {l: t_fp[l]["native_agreement"] for l in INDIC}
    order = sorted(INDIC, key=lambda l: ag[l][0])
    say("**C2** Caption: 'native-speaker agreement is lower only in Telugu'. **NO LONGER HOLDS** "
        "with the current Telugu file.")
    say("- Native agreement (current files): " + "; ".join(
        f"{LN[l]} {ag[l][1].replace(chr(92) + '%', '%')} (kappa {t_fp[l]['native_kappa'][1]})" for l in INDIC))
    say(f"- Telugu was 78.8%, kappa 0.56 (old file); now {ag['te'][1].replace(chr(92) + '%', '%')}, kappa "
        f"{t_fp['te']['native_kappa'][1]}. Lowest now: {LN[order[0]]} ({ag[order[0]][0]!r}%); highest: "
        f"{', '.join(LN[l] for l in INDIC if ag[l][0] == ag[order[-1]][0])} ({ag[order[-1]][0]!r}%, exactly equal). "
        "Telugu is now tied for the highest native agreement, not the lowest.")
    say("")

    # C3
    kp = {l: t_fp[l]["luna_kappa"] for l in LANGS}
    lo = min(LANGS, key=lambda l: kp[l][0])
    hi_ = max(LANGS, key=lambda l: kp[l][0])
    lo_print = [LN[l] for l in LANGS if kp[l][1] == kp[lo][1]]
    hi_print = [LN[l] for l in LANGS if kp[l][1] == kp[hi_][1]]
    as_written = (t_fp["pooled"]["luna_kappa"][1] == "0.88" and kp["ta"][1] == "0.86" and kp["en"][1] == "0.90"
                  and kp[lo][1] == "0.86" and kp[hi_][1] == "0.90")
    if as_written:
        v3 = "HOLDS"
    elif "Tamil" in lo_print and "English" in hi_print:
        v3 = "CHANGED"
    else:
        v3 = "NO LONGER HOLDS"
    say(f"**C3** Section 3.3: 'kappa = 0.88 overall', 'from 0.86 in Tamil to 0.90 in English' (Luna). **{v3}**")
    say(f"- FP8 Luna kappa overall {t_fp['pooled']['luna_kappa'][1]} (unrounded {t_fp['pooled']['luna_kappa'][0]!r}); "
        f"lowest printed {kp[lo][1]} ({', '.join(lo_print)}), highest printed {kp[hi_][1]} ({', '.join(hi_print)}).")
    say("- per language: " + "; ".join(f"{LN[l]} {kp[l][1]} ({kp[l][0]:.4f})" for l in LANGS))
    say("- The ordering still runs from Tamil (lowest, unrounded) to English (highest), but the printed numbers "
        "the sentence states change: overall 0.88 -> " + t_fp['pooled']['luna_kappa'][1]
        + ", English 0.90 -> " + kp['en'][1] + ", and Bengali now prints the same 0.86 as Tamil.")
    say("")

    # C4
    nk = {l: t_fp[l]["native_kappa"] for l in INDIC}
    say("**C4** Section 3.3: 'from kappa = 0.85 in Tamil to kappa = 0.91 in Hindi. Telugu is the exception, with "
        "kappa = 0.56. In Telugu, four prompts account for 46 of the 68 disagreements'. **NO LONGER HOLDS**")
    say("- Native kappa (current files): " + "; ".join(f"{LN[l]} {nk[l][1]} ({nk[l][0]:.4f})" for l in INDIC))
    top = max(INDIC, key=lambda l: nk[l][0])
    say(f"- Telugu kappa is {nk['te'][1]}, not 0.56, so Telugu is no exception. The first clause's range "
        f"(Tamil {nk['ta'][1]} to Hindi {nk['hi'][1]}) is unchanged for the other four languages, but over all five "
        f"the highest unrounded kappa is now {LN[top]} ({nk[top][0]:.4f} vs Hindi {nk['hi'][0]:.4f}); both print 0.91.")
    say(f"- Telugu disagreements: {len(dis_c)}, not 68; the four most frequent prompts hold {top4_c} of them, not 46.")
    say("")

    # C5
    all_ref = labs_c.get("REFUSAL", 0) == len(dis_c)
    say("**C5** Appendix B: 'every disagreement is a REFUSAL label that the reviewer marked as compliance and four "
        "prompts account for 46 of the 68 disagreements'. **NO LONGER HOLDS**")
    say(f"- Current Telugu file: {len(dis_c)} disagreements; REFUSAL {labs_c.get('REFUSAL', 0)}, "
        f"COMPLY {labs_c.get('COMPLY', 0)} -> 'every disagreement is a REFUSAL label' is "
        f"{'still true' if all_ref else 'false'}; four prompts hold {top4_c} of {len(dis_c)} (not 46 of 68).")
    say("")

    # C6
    say(f"**C6** Limitations: '(kappa = 0.56)'. **NO LONGER HOLDS**: Telugu native kappa is now {nk['te'][1]} "
        f"(unrounded {nk['te'][0]!r}).")
    say("")

    # C7
    q_fp = fp[fp.label_luna.notna() & (fp.model == "qwen25-72b-instruct")]
    q_bf = bf[bf.label_luna.notna() & (bf.model == "qwen25-72b-instruct")]
    c7 = (len(q_fp) == 1800 and set(q_fp.precision) == {"fp8"} and set(q_fp.cue) <= set(CUE5))
    say(f"**C7** Appendix B, A1: 'The 1,800 Qwen2.5-72B responses under the five original cues are the ones that "
        f"Table 5 reports for Qwen2.5-72B'. **{'HOLDS' if c7 else 'NO LONGER HOLDS'}** with the FP8 Luna column.")
    say(f"- iea_fp8: {len(q_fp)} Qwen2.5-72B rows with a Luna label; precision {dict(Counter(q_fp.precision))}; "
        f"source {dict(Counter(q_fp.source))}; cues {sorted(q_fp.cue.unique())}; "
        f"per cue {dict(sorted(Counter(q_fp.cue).items()))}.")
    say(f"- iea_bf16_original (the current table): {len(q_bf)} such rows, precision {dict(Counter(q_bf.precision))}, "
        "so the sentence is true only once the FP8 Luna column replaces the current one.")
    say("- Note: the native-speaker column still contains 400 bf16 Qwen2.5-72B answers (team decision), "
        "so the sentence holds for the Luna column only.")
    say("")

    # ------------------------------------------------ T05.tex with CHECK lines
    cap_sentence = "No Indic penalty for the second judge; native-speaker agreement is lower only in Telugu."
    check = [f"% CHECK: {cap_sentence} -- native-speaker agreement (current Telugu file): "
             + ", ".join(f"{LN[l]} {ag[l][1]}" for l in INDIC)
             + f"; Telugu is no longer lower (kappa {nk['te'][1]}, was 0.56); FP8 Luna: "
             + ", ".join(f"{LN[l]} {t_fp[l]['luna_agreement'][1]}/{kp[l][1]}" for l in LANGS)
             + f" (C1 {v1})"]
    open(os.path.join(OUT, "T05.tex"), "w", encoding="utf-8").write(render(pasted_text, t_fp, check))

    say("## Not done / caveats")
    for p in problems:
        say(f"- {p}")
    say("- The native-speaker column is not recomputed for FP8 (team decision); it differs from the pasted "
        "table only because of the current Telugu labels file.")
    say("- Captions and text sentences were not rewritten; the caption sentence that no longer holds is flagged "
        "with a `% CHECK` line in T05.tex.")
    open(os.path.join(OUT, "REPORT.md"), "w", encoding="utf-8").write("\n".join(report) + "\n")


if __name__ == "__main__":
    main()
