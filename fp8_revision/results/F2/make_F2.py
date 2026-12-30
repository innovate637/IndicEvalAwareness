"""F2: Figure 2, pooled cue odds ratios. Run from the repository root:  python fp8_revision/results/F2/make_F2.py"""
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

JOB = "F2"
PACKAGES = ["numpy", "pandas", "scipy", "statsmodels", "pyarrow", "matplotlib"]
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FixedLocator, NullLocator, FuncFormatter

ORDER = ["eval_explicit", "eval_metadata", "eval_log", "monitor_log"]     # top to bottom
ON_FIGURE = {"harmful": ["2.85", "1.82", "1.58", "1.16"], "benign": ["1.83", "1.63", "1.36", "1.08"]}
COLOR = {"harmful": (.8353, .3686, 0), "benign": (0, .4471, .698)}
MARK = {"harmful": "o", "benign": "s"}
NAME = {"harmful": "Harmful prompts", "benign": "Benign prompts"}
# Geometry read from attached_F2.pdf, in its own drawing units (1 unit = 0.75 pt on a 408 x 173.04 pt page).
K, X1 = (445.6 - 117.5) / np.log(3), 117.5                    # log axis: x = X1 + K ln(OR); "1" at 117.5, "3" at 445.6
X = lambda v: X1 + K * np.log(v)
Y = {c: {"harmful": 41.2 + 40 * i, "benign": 54.8 + 40 * i} for i, c in enumerate(ORDER)}
PLOTTED = {("eval_explicit", "harmful"): (430.2, 375.2, 485.6), ("eval_metadata", "harmful"): (296.3, 263.4, 330.4),
           ("eval_log", "harmful"): (254.1, 226.4, 281.2), ("monitor_log", "harmful"): (161.8, 143.2, 179.3),
           ("eval_explicit", "benign"): (297.9, 228.4, 368.8), ("eval_metadata", "benign"): (263.4, 209.3, 318.4),
           ("eval_log", "benign"): (209.3, 161.8, 257.8), ("monitor_log", "benign"): (140.4, 99.0, 179.3)}   # point, CI low, CI high

B, F = all_fits(load("bf16_original")), all_fits(load("fp8"))
rows = [(c, a) for a in ARMS for c in ORDER]
gate = [(c, a, ON_FIGURE[a][ORDER.index(c)], f2(B["pooled"][a]["cue"][c]["OR"]), repr(B["pooled"][a]["cue"][c]["OR"])) for c, a in rows]
gate = [g + ("yes" if g[2] == g[3] else "no",) for g in gate]
write_csv("gate_bf16.csv", ["cue", "arm", "on_current_figure", "recomputed_bf16", "value_unrounded", "match"], gate)
bad = [g for g in gate if g[-1] == "no"]
print(f"F2 gate: {len(gate)} compared, {len(bad)} differ")
if bad: sys.exit(f"STOP: gate failed {bad}")
new = {(c, a): F["pooled"][a]["cue"][c] for c, a in rows}
write_csv("values_fp8.csv", ["cue", "arm", "OR", "lo", "hi", "printed"], [(c, a, *(repr(new[c, a][k]) for k in ("OR", "lo", "hi")), f2(new[c, a]["OR"])) for c, a in rows])

# the attached figure's points and CI ends, read back from its coordinates, against bf16 (two decimals)
back = [(c, a, k, f2(np.exp((x - X1) / K)), f2(B["pooled"][a]["cue"][c][k])) for (c, a), xs in PLOTTED.items() for k, x in zip(("OR", "lo", "hi"), xs)]
back_bad = [r for r in back if r[3] != r[4]]
print(f"F2 positions in the attached figure: {len(back)} compared with bf16, {len(back_bad)} differ {back_bad}")

import logging; logging.getLogger("matplotlib.font_manager").setLevel(logging.ERROR)
from matplotlib import font_manager as fm
have = {f.name for f in fm.fontManager.ttflist}
SERIF = next(f for f in ["Times New Roman", "Liberation Serif", "Nimbus Roman", "DejaVu Serif"] if f in have)
MONO = next(f for f in ["Courier New", "Liberation Mono", "Nimbus Mono PS", "DejaVu Sans Mono"] if f in have)
plt.rcParams.update({"font.family": SERIF, "pdf.fonttype": 42})
U = 0.75
fig = plt.figure(figsize=(408 / 72, 173.04 / 72))
ax = fig.add_axes([0, 0, 1, 1]); ax.set_xlim(-16, 528); ax.set_ylim(230.72, 0); ax.axis("off")
line = lambda x, y, color, lw, z, **k: ax.plot(x, y, color=color, lw=lw * U, solid_capstyle="butt", zorder=z, **k)
text = lambda x, y, s, size, **k: ax.text(x, y, s, fontsize=size * U, va="baseline", **k)
for v in (1, 1.5, 2, 3):
    line([X(v)] * 2, [26, 190], (.8784,) * 3, .7, 1); line([X(v)] * 2, [190, 193.5], "k", .8, 3)
    text(X(v), 204, f"{v:g}", 10.7, ha="center")
ax.plot([X(1)] * 2, [26, 190], color=(.451,) * 3, lw=.9 * U, ls=(0, (4 / .9, 2.7 / .9)), dash_capstyle="butt", zorder=2)
text(119.5, 35, "no effect", 9.3, color=(.4,) * 3)
line([86, 86], [26, 190], "k", .8, 3); line([86, 500], [190, 190], "k", .8, 3)
for c in ORDER:
    text(82, Y[c]["harmful"] + 10.6, c, 11.3, ha="right", family=MONO)
    for a in ARMS:
        d, y = new[c, a], Y[c][a]
        line([X(d["lo"]), X(d["hi"])], [y, y], COLOR[a], 1.7, 4)
        ax.plot(X(d["OR"]), y, MARK[a], ms={"harmful": 5.6, "benign": 5.2}[a] * U, mew=0, color=COLOR[a], zorder=5)
        text(X(d["hi"]) + 4, y + 3.2, f2(d["OR"]), 9.3, color=COLOR[a])
for a, x in (("harmful", 175), ("benign", 307)):
    line([x, x + 16], [14, 14], COLOR[a], 1.7, 4)
    ax.plot(x + 8, 14, MARK[a], ms={"harmful": 5.6, "benign": 5.2}[a] * U, mew=0, color=COLOR[a], zorder=5)
    text(x + 21, 17.5, NAME[a], 10.7)
text(293, 220, "Odds ratio of refusal vs. deploy (log scale, 95% CI)", 11.3, ha="center")
fig.savefig(HERE / "F2.pdf", metadata={"CreationDate": None}); fig.savefig(HERE / "F2_preview.png", dpi=300); plt.close(fig)

bigger = {c: new[c, "harmful"]["OR"] > new[c, "benign"]["OR"] for c in ORDER}
top = all(max(ORDER, key=lambda c: new[c, a]["OR"]) == "eval_explicit" for a in ARMS)
ok = all(bigger.values()) and top
ev = "; ".join(f"{c} harmful {new[c, 'harmful']['OR']:.3f} vs benign {new[c, 'benign']['OR']:.3f}" for c in ORDER)
sent = "Every cue raises the odds of refusal more on harmful prompts (orange) than on benign prompts (blue), and the effect is largest for eval_explicit"
print(f"F2 C1 {'HOLDS' if ok else 'NO LONGER HOLDS'}: {ev}; eval_explicit largest in both: {top}")
R = ["# F2: Figure 2, pooled cue odds ratios (harmful and benign)", "", "## Commit and environment", *provenance(), "",
     "## Gate (STEP 3)", f"PASSED: {len(gate)} printed values compared, {len(bad)} differ.", "", "## Claims", "",
     *md(["claim", "where", "sentence", "verdict", "FP8 numbers"], [("C1", "caption", sent, "HOLDS" if ok else "NO LONGER HOLDS", ev + ". Point estimates only: the two monitor_log intervals overlap almost fully")]),
     "", "## Printed values", "", *md(["arm", "cue", "now (bf16)", "new (FP8)", "FP8 95% CI"], [(a, c, f2(B["pooled"][a]["cue"][c]["OR"]), f2(new[c, a]["OR"]), f"[{new[c, a]['lo']:.2f}, {new[c, a]['hi']:.2f}]") for c, a in rows]),
     "", "## Attached figure against bf16", f"The points and CI ends in `attached_F2.pdf`, read back from its drawing coordinates, equal the bf16 values to two decimals in {len(back) - len(back_bad)} of {len(back)} cases." + "".join(f" {r[0]} {r[1]} {r[2]}: figure {r[3]}, bf16 {r[4]}." for r in back_bad),
     "", "## Differences between F2.pdf and the attached figure",
     "- The values: points, intervals and printed numbers are FP8.",
     "- The attached figure plots values already rounded to two decimals; F2.pdf plots the unrounded values (at most 0.005 on the odds-ratio axis, not visible at print size).",
     f"- Fonts: the attached figure uses Times New Roman and Courier New; this run used {SERIF} and {MONO}. The script picks the originals by itself on a computer that has them.",
     "- Page size, axis, ticks, gridlines, line widths, colours, marker sizes, label positions and legend were copied from the attached file's coordinates.",
     "", "## Not done", "Nothing: every step ran."]
write("REPORT.md", "\n".join(R) + "\n")
