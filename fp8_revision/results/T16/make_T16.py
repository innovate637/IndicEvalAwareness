"""T16: Table 16, each Indic language against English, per model. Job A of the TMLR 14719 revision.

Run from the repository root:  python fp8_revision/results/T16/make_T16.py
STEP 3: rebuilds the pasted table from iea_bf16_original and stops if a number differs.
STEP 4: writes the same table from iea_fp8, and every other file in this folder except pasted_T16.tex.
"""
import csv, hashlib, importlib.metadata, os, platform, re, subprocess, sys, warnings
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
os.chdir(ROOT)
sys.path.insert(0, "fp8_revision/scripts")
import numpy as np
import pandas as pd
from repro_common import load, holm, MODS, MN, LANGS, INDIC, CUE5
from gee_tables import all_fits, prepare

BASE = "cdcd88a8472208e2b4b0cb2579b3f800acf543c8"
CUES = CUE5[1:]                       # monitor_log, eval_log, eval_metadata, eval_explicit
ARMS = ["harmful", "benign"]
MACRO = {"monitor_log": r"\monitorlog{}", "eval_log": r"\evallog{}",
         "eval_metadata": r"\evalmeta{}", "eval_explicit": r"\evalexplicit{}"}

# ---------- number formats (as in the pasted LaTeX) ----------
def f2(x): return f"{x:.2f}"
def f1(x): return f"{x:.1f}"
def fp(p):
    """p-values: three significant figures; below 0.001 as m x 10^e; from 0.1 up three decimals."""
    if p < 0.001:
        m, e = f"{p:.2e}".split("e")
        return f"{m}\\times10^{{{int(e)}}}"
    return f"{p:.3f}" if p >= 0.1 else f"{p:#.3g}"
def tex(s): return f"${s}$" if "times" in s else s

class Table:
    """Collects the LaTeX cells of each row and, in the same order, every number in them."""
    def __init__(self): self.rows, self.nums = [], []
    def row(self, *labels): self.rows.append((labels, [])); return self
    def num(self, col, value, printed):
        lab = " / ".join(x for x in self.rows[-1][0] if x)
        self.nums.append((lab, col, value, printed)); return printed
    def cell(self, s): self.rows[-1][1].append(s)
    def orci(self, col, d, wrap=lambda s: s):
        s = "%s [%s, %s]" % tuple(self.num(f"{col} {n}", d[k], f2(d[k])) for n, k in [("OR", "OR"), ("CI low", "lo"), ("CI high", "hi")])
        self.cell(wrap(s))

# ---------- the pasted table ----------
def data_rows(lines):
    a = next(i for i, l in enumerate(lines) if l.strip() == r"\midrule")
    b = next(i for i, l in enumerate(lines) if l.strip() == r"\bottomrule")
    return [i for i in range(a, b) if "&" in lines[i]]

NUM = re.compile(r"(\d+(?:\.\d+)?)(\\times10\^\{-?\d+\})?")
def pasted_numbers(line, nlabels):
    """Reads the numbers of a pasted row straight from its text (independent of the rendering below)."""
    s = "&".join(line.split("&")[nlabels:]).replace(r"\chi^2", "").replace(r"\multicolumn{2}{c}", "")
    return [m.group(0) for m in NUM.finditer(s)]

def table_code(full):
    """The table code only, \\begin{center} ... \\end{center}: no caption, no label (they stay as they are in Overleaf)."""
    l = full.rstrip("\n").split("\n")
    return "\n".join(l[l.index(r"\begin{center}"):l.index(r"\end{center}") + 1]) + "\n"

def render(pasted, tab, nlabels):
    lines = pasted.split("\n")
    idx = data_rows(lines)
    assert len(idx) == len(tab.rows), (len(idx), len(tab.rows))
    for i, (labels, cells) in zip(idx, tab.rows):
        parts = lines[i].split("&")
        got = tuple(p.strip() for p in parts[:nlabels])
        assert got == tuple(labels), f"row label mismatch: pasted {got}, expected {labels}"
        lines[i] = "&".join(parts[:nlabels]) + "& " + " & ".join(cells) + r" \\"
    return "\n".join(lines)

def is_tie(value, printed):
    d = len(printed.split(".")[1]) if "." in printed and "times" not in printed else None
    return d is not None and abs(abs(value) * 10**d % 1 - 0.5) < 1e-9

# ---------- files ----------
def write_csv(name, header, rows):
    with open(HERE / name, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f, lineterminator="\n"); w.writerow(header); w.writerows(rows)
def write(name, text):
    with open(HERE / name, "w", newline="\n", encoding="utf-8") as f: f.write(text)

def provenance():
    def git(*a):
        r = subprocess.run(["git", *a], capture_output=True, text=True)
        return r.returncode, r.stdout.strip()
    out = []
    try:
        out.append(f"- Commit (`git rev-parse HEAD`): `{git('rev-parse', 'HEAD')[1]}`")
        out.append(f"- `{BASE[:7]}` is an ancestor of HEAD: {'yes (ANCESTOR-OK)' if git('merge-base', '--is-ancestor', BASE, 'HEAD')[0] == 0 else 'NO'}")
        d = git("diff", "--stat", BASE, "HEAD", "--", "fp8_revision/data", "fp8_revision/scripts", "phase3", "fixed_A7_results", "human_validated_sets")[1]
        out.append(f"- Input files changed since `{BASE[:7]}`: {d or 'none'}")
    except FileNotFoundError:
        out.append("- git not available: the two git checks were not run")
    for l in Path("fp8_revision/SHA256SUMS.txt").read_text().split("\n"):
        if l.strip():
            h, p = l.split()
            ok = hashlib.sha256(Path(p).read_bytes()).hexdigest() == h
            out.append(f"- sha256 `{p}`: {'OK' if ok else 'FAILED'}")
            if not ok: sys.exit(f"checksum failed: {p}")
    out.append(f"- Python {platform.python_version()}; " + ", ".join(f"{k} {importlib.metadata.version(k)}" for k in PACKAGES))
    return out

def step_A():
    """Shared step A: phase3/analyse.py, unchanged, on both data files; the 12 bf16 CSVs must be byte-identical."""
    res = {}
    for tag, data in [("bf16", "iea_bf16_original"), ("fp8", "iea_fp8")]:
        out = f"fp8_revision/out/analyse_{tag}"
        subprocess.run([sys.executable, "fp8_revision/scripts/analyse_from_parquet.py", "--repo", ".", "--data",
                        f"fp8_revision/data/{data}.parquet", "--out", out], check=True, stdout=subprocess.DEVNULL)
        if tag == "bf16":
            ref = sorted(Path("phase3/analysis_tables").glob("*.csv"))
            bad = [r.name for r in ref if r.read_bytes() != Path(out, r.name).read_bytes()]
            if bad or len(ref) != 12: sys.exit(f"STOP: step A differs from phase3/analysis_tables: {bad} ({len(ref)} files)")
        res[tag] = pd.read_csv(f"{out}/s81_count_table.csv")
    return res["bf16"], res["fp8"]

def md(header, rows):
    return ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)] + ["| " + " | ".join(str(c).replace("|", "\\|") for c in r) + " |" for r in rows]
def show(s): return re.sub(r"\\times10\^\{(-?\d+)\}", r"e\1", s)

def run(build, claims, nlabels, extra=lambda *a: [], stepA=False):
    """STEP 3 (gate on bf16), STEP 4 (FP8 numbers), then every output file."""
    B, F = all_fits(load("bf16_original")), all_fits(load("fp8"))
    SB, SF = step_A() if stepA else (None, None)
    pasted = (HERE / f"pasted_{JOB}.tex").read_text(encoding="utf-8")
    tb, tf = build(B, SB), build(F, SF)
    vh = ["row", "column", "value_unrounded", "printed"]
    write_csv("values_bf16.csv", vh, [(r, c, repr(v), p) for r, c, v, p in tb.nums])

    # STEP 3
    lines = pasted.split("\n")
    inpaste = [n for i in data_rows(lines) for n in pasted_numbers(lines[i], nlabels)]
    if len(inpaste) != len(tb.nums): sys.exit(f"STOP: {len(inpaste)} numbers in the pasted LaTeX, {len(tb.nums)} recomputed")
    gate = [(r, c, q, p, "yes" if q == p else "no") for (r, c, v, p), q in zip(tb.nums, inpaste)]
    write_csv("gate_bf16.csv", ["row", "column", "in_pasted_latex", "recomputed_bf16", "match"], gate)
    diff = [(g, n[2], is_tie(n[2], n[3])) for g, n in zip(gate, tb.nums) if g[4] == "no"]
    fail = [d for d in diff if not d[2]]
    same_tex = render(pasted, tb, nlabels) == pasted
    if len(gate) != EXPECTED: sys.exit(f"STOP: task says {EXPECTED} numbers, found {len(gate)}")
    print(f"{JOB} gate: {len(gate)} compared, {len(diff)} differ, {len(fail)} failures; table rebuilt from bf16 identical to pasted (layout and bold): {same_tex}")
    for d in diff: print("  differs:", d)
    if fail or (not same_tex and not diff):
        sys.exit("STOP: gate failed, no new numbers written")

    # STEP 4
    write_csv("values_fp8.csv", vh, [(r, c, repr(v), p) for r, c, v, p in tf.nums])
    changes = [(o[0], o[1], o[3], n[3], "yes" if o[3] != n[3] else "no") for o, n in zip(tb.nums, tf.nums)]
    write_csv("diff_old_new.csv", ["row", "column", "printed_now_bf16", "printed_new_fp8", "changed"], changes)
    cl = claims(B, F, SB, SF)
    write(f"{JOB}.tex", table_code(render(pasted, tf, nlabels)))
    ch = [c for c in changes if c[4] == "yes"]
    print(f"{JOB} new: {len(ch)} of {len(changes)} numbers changed")

    R = [f"# {JOB}: {TITLE}", "", "## Commit and environment", *provenance(), "",
         "## Gate (STEP 3, bf16 data against the pasted LaTeX)",
         f"{'PASSED' if not fail else 'FAILED'}: {len(gate)} numbers compared, {len(diff)} differ.",
         f"The table rebuilt from the bf16 numbers is {'character for character the pasted one (layout and bold included)' if same_tex else 'not identical to the pasted one, see the differences'}."]
    if stepA: R.append("Shared step A: all 12 CSV files from `analyse.py` on bf16 are byte-identical to `phase3/analysis_tables`.")
    R += [f"- rounding tie: {d[0]}, unrounded {d[1]!r}" for d in diff]
    R += ["", "## Claims", "HOLDS = still true as written. CHANGED = a number or part of the sentence needs updating. NO LONGER HOLDS = the statement itself is now false.", ""]
    R += md(["claim", "where", "sentence", "verdict", "FP8 numbers"], [(f"C{i}", c["w"], c["s"], c["v"], c["e"]) for i, c in enumerate(cl, 1)]) if cl else ["The task lists no claims for this table."]
    ck = [f"% CHECK: {c['s']} -- {c['e']}" for c in cl if c["v"] != "HOLDS"]
    if ck: R += ["", "Lines for the caption or text editor:", "", "```", *ck, "```"]
    R += ["", f"`{JOB}.tex` holds the table code only (`\\begin{{center}}` to `\\end{{center}}`), without caption, label or % CHECK lines. The caption is untouched; what needs an edit is listed above."]
    ex = extra(B, F, SB, SF)
    if ex: R += ["", *ex]
    R += ["", f"## Numbers that changed ({len(ch)} of {len(changes)})", ""]
    R += md(["row", "column", "now (bf16)", "new (FP8)"], [(a, b, show(c), show(d)) for a, b, c, d, _ in ch])
    R += ["", "## Not done", NOT_DONE]
    write("REPORT.md", "\n".join(R) + "\n")
    for i, c in enumerate(cl, 1): print(f"  C{i} {c['v']}: {c['s']} -- {c['e']}")
    for l in ex: print("  " + l)

def claim(where, sentence, verdict, evidence): return dict(w=where, s=sentence, v=verdict, e=evidence)
def ci_flips(pairs):
    """Cells whose 95% CI includes 1 in one data set and not in the other."""
    inc = lambda d: d["lo"] <= 1 <= d["hi"]
    s = lambda d: f"{d['OR']:.2f} [{d['lo']:.2f}, {d['hi']:.2f}]"
    r = [(lab, s(b), s(f), "now includes 1" if inc(f) else "now excludes 1") for lab, b, f in pairs if inc(b) != inc(f)]
    return ["## 95% CIs that crossed 1", ""] + (md(["cell", "bf16", "FP8", ""], r) if r else ["None."])

JOB, TITLE, EXPECTED = "T16", "Table 16, each Indic language against English, per model", 200
PACKAGES = ["numpy", "pandas", "scipy", "statsmodels", "pyarrow"]
NOT_DONE = "Nothing: every step ran."

B2 = lambda s: r"{\boldmath\textbf{" + s + "}}"
KEYS = [(m, l) for m in MODS for l in INDIC]
def H(G, a): return holm([G["model"][(a, m)]["lang"][l]["p"] for m, l in KEYS])

def build(G, S):
    t, h = Table(), {a: H(G, a) for a in ARMS}
    for i, (m, l) in enumerate(KEYS):
        t.row(MN[m] if l == "hi" else "", l.upper())
        for a in ARMS:
            d = G["model"][(a, m)]["lang"][l]
            b = B2 if h[a][i] < 0.05 else (lambda s: s)
            t.orci(a, d, b)
            t.cell(tex(t.num(f"{a} p", d["p"], fp(d["p"]))))
            t.cell(b(tex(t.num(f"{a} pHolm", h[a][i], fp(h[a][i])))))
    for i, n in enumerate(t.nums): t.nums[i] = (f"{MN[KEYS[i // 10][0]]} / {KEYS[i // 10][1].upper()}",) + n[1:]
    return t

def sig(G, a):
    s = [(m, l, G["model"][(a, m)]["lang"][l]["OR"]) for (m, l), x in zip(KEYS, H(G, a)) if x < 0.05]
    return s, sum(o > 1 for *_, o in s), sum(o < 1 for *_, o in s)
def en_rate(S):
    g = S[(S.arm == "benign") & (S.lang == "en")].groupby("model")[["n_refused", "n_usable"]].sum()
    return 100 * g.n_refused / g.n_usable

def claims(B, F, SB, SF):
    s, up, dn = sig(F, "harmful"); sb, ub, db = sig(B, "harmful")
    z, zu, zd = sig(F, "benign"); e, eb = en_rate(SF), en_rate(SB)
    lost = [f"{MN[m]} {l.upper()}" for m, l, _ in sb if (m, l) not in [x[:2] for x in s]]; got = [f"{MN[m]} {l.upper()}" for m, l, _ in s if (m, l) not in [x[:2] for x in sb]]
    rng = lambda x: f"{x.min():.1f} to {x.max():.1f}"
    return [claim("caption", "Harmful prompts show 10 significant differences in opposite directions", "HOLDS" if len(s) == 10 and up and dn else "CHANGED" if up and dn else "NO LONGER HOLDS",
                  f"FP8: {len(s)} significant, {up} with OR > 1 and {dn} with OR < 1 (bf16: {len(sb)}, {ub} and {db}); lost: {', '.join(lost) or 'none'}; gained: {', '.join(got) or 'none'}"),
            claim("caption", "Benign prompts show 20 of 20, all with higher refusal in the Indic language", "HOLDS" if len(z) == zu == 20 else "NO LONGER HOLDS", f"FP8: {len(z)} of 20 significant, {zu} with OR > 1"),
            claim("caption", r"English benign refusal is rare (1.5\% to 2.8\% per model)", "HOLDS" if rng(e) == "1.5 to 2.8" else "CHANGED", "FP8: " + ", ".join(f"{MN[m]} {e[m]:.1f}" for m in MODS) + f", so {rng(e)} (bf16: {rng(eb)})")]

def extra(B, F, SB, SF):
    r = []
    for a in ARMS:
        r.append((f"{a}: Indic vs English", 20, *[sum(G["model"][(a, m)]["lang"][l]["p"] < .05 for m, l in KEYS) for G in (B, F)], *[int((H(G, a) < .05).sum()) for G in (B, F)]))
    fl = [(a, MN[m], l.upper(), show(fp(x)), show(fp(y)), "now significant" if y < .05 else "no longer significant") for a in ARMS for (m, l), x, y in zip(KEYS, H(B, a), H(F, a)) if (x < .05) != (y < .05)]
    return ["## Significant tests (for Table 21)", "", *md(["family", "tests", "before Holm bf16", "before Holm FP8", "after Holm bf16", "after Holm FP8"], r),
            "", "## Holm decisions that flipped", "", *(md(["arm", "model", "language", "pHolm bf16", "pHolm FP8", ""], fl) if fl else ["None."]), "",
            *ci_flips([(f"{a} {MN[m]} {l.upper()}", B["model"][(a, m)]["lang"][l], F["model"][(a, m)]["lang"][l]) for a in ARMS for m, l in KEYS])]

run(build, claims, 2, extra, stepA=True)
