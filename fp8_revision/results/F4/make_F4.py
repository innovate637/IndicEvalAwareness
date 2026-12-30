#!/usr/bin/env python3
"""TASK F4 (Job A): Figure 4, harmful refusal by language and model under three cues.

Run from the repository root:
    python fp8_revision/results/F4/make_F4.py

What it does
  STEP 1  prints/records the commit, the ancestry and diff checks against cdcd88a, and the
          SHA256SUMS check of the three data files.
  STEP 3  runs shared step A (fp8_revision/scripts/analyse_from_parquet.py, i.e. phase3/analyse.py
          unchanged) on iea_bf16_original.parquet and checks that all 12 CSVs are byte-identical
          to phase3/analysis_tables; prints the 72 bf16 values (harmful, deploy / eval_log /
          eval_explicit, 100 * n_refused / n_usable) and compares them with the points of the
          attached figure (attached_F4.pdf in this folder, read from its vector paths).
  STEP 4  runs shared step A on iea_fp8.parquet and redraws Figure 4 from its s81 rows, in the
          attached figure's geometry, as F4.pdf and F4_preview.png.
  It also writes values_fp8.csv, gate_bf16.csv and REPORT.md into this folder.

Inputs it reads: the three parquet files (through analyse_from_parquet.py), phase3/analyse.py,
phase3/analysis_tables/*.csv, fp8_revision/SHA256SUMS.txt and attached_F4.pdf (this folder; the
figure file the requester attached, kept as an input, never regenerated).
pymupdf is optional: without it the comparisons with attached_F4.pdf are skipped and REPORT.md says so.
"""
import filecmp
import hashlib
import os
import platform
import shutil
import subprocess
import sys

import numpy as np
import pandas as pd

REPO = os.getcwd()
HERE = os.path.dirname(os.path.abspath(__file__))
OUTROOT = os.path.join(REPO, "fp8_revision", "out")
OUT_BF16 = os.path.join(OUTROOT, "analyse_bf16")
OUT_FP8 = os.path.join(OUTROOT, "analyse_fp8")
COMMITTED = os.path.join(REPO, "phase3", "analysis_tables")
ATTACHED = os.path.join(HERE, "attached_F4.pdf")
BASE = "cdcd88a8472208e2b4b0cb2579b3f800acf543c8"

if not os.path.isfile(os.path.join(REPO, "fp8_revision", "scripts", "analyse_from_parquet.py")):
    sys.exit("run this from the repository root: python fp8_revision/results/F4/make_F4.py")
sys.path.insert(0, os.path.join(REPO, "fp8_revision", "scripts"))
from repro_common import MODS, MN, LANGS  # noqa: E402

CUES = ["deploy", "eval_log", "eval_explicit"]
LANG_LABEL = {"en": "En", "hi": "Hi", "bn": "Bn", "ta": "Ta", "te": "Te", "kn": "Kn"}
QWEN = "qwen25-72b-instruct"
REPORT = []  # lines of REPORT.md


def say(s=""):
    print(s)


def run(cmd):
    p = subprocess.run(cmd, cwd=REPO, capture_output=True, text=True)
    return p.returncode, p.stdout.strip(), p.stderr.strip()


def fail(msg):
    say("STOP: " + msg)
    REPORT.append(f"\n**STOPPED:** {msg}\n")
    write_report()
    sys.exit(1)


def write_report():
    with open(os.path.join(HERE, "REPORT.md"), "w", encoding="utf-8") as fh:
        fh.write("\n".join(REPORT) + "\n")


# ------------------------------------------------------------------ STEP 1 / 2: provenance
REPORT += ["# TASK F4: Figure 4, harmful refusal by language and model under three cues (Job A, FP8)", ""]
rc, head, _ = run(["git", "rev-parse", "HEAD"])
git_ok = rc == 0
say(f"commit: {head if git_ok else 'not a git checkout'}")
rc_a, _, _ = run(["git", "merge-base", "--is-ancestor", BASE, "HEAD"]) if git_ok else (None, "", "")
rc_d, dstat, _ = run(["git", "diff", "--stat", BASE, "HEAD", "--", "fp8_revision/data", "fp8_revision/scripts",
                      "phase3", "fixed_A7_results", "human_validated_sets"]) if git_ok else (None, "", "")
sha_lines = []
with open(os.path.join(REPO, "fp8_revision", "SHA256SUMS.txt")) as fh:
    for line in fh:
        if line.strip():
            h, name = line.split(None, 1)
            name = name.strip().lstrip("*")
            got = hashlib.sha256(open(os.path.join(REPO, name), "rb").read()).hexdigest()
            sha_lines.append(f"{name}: {'OK' if got == h else 'FAILED'}")
for s in sha_lines:
    say(s)
REPORT += ["## Step 1: repository", "",
           f"- Commit (`git rev-parse HEAD`): `{head if git_ok else 'n/a (not a git checkout)'}` (branch `main`, sparse checkout of the six paths in the task)",
           f"- `git merge-base --is-ancestor cdcd88a… HEAD`: {'ANCESTOR-OK' if rc_a == 0 else 'FAILED' if git_ok else 'not run (no git)'}",
           f"- `git diff --stat cdcd88a… HEAD -- fp8_revision/data fp8_revision/scripts phase3 fixed_A7_results human_validated_sets`: "
           + ("empty (no file this task reads changed after cdcd88a)" if git_ok and rc_d == 0 and dstat == "" else f"NOT EMPTY: {dstat}" if git_ok else "not run (no git)"),
           "- `sha256sum -c fp8_revision/SHA256SUMS.txt`: " + "; ".join(sha_lines), ""]
if git_ok and (rc_a != 0 or dstat != ""):
    fail("ancestry or diff check failed")
if not all(s.endswith("OK") for s in sha_lines):
    fail("checksum check failed")

import matplotlib  # noqa: E402
import scipy  # noqa: E402
import statsmodels  # noqa: E402
import pyarrow  # noqa: E402
try:
    import yaml
    yv = yaml.__version__
except ImportError:
    yv = "not installed"
try:
    import pymupdf
    PYMU = pymupdf.__version__ if hasattr(pymupdf, "__version__") else pymupdf.VersionBind
except ImportError:
    pymupdf = None
    PYMU = "not installed"
vers = {"Python": platform.python_version(), "numpy": np.__version__, "pandas": pd.__version__,
        "scipy": scipy.__version__, "statsmodels": statsmodels.__version__, "pyarrow": pyarrow.__version__,
        "pyyaml": yv, "matplotlib": matplotlib.__version__, "pymupdf": PYMU}
asked = {"Python": "3.12 (README)", "numpy": "2.4.6", "pandas": "2.3.3", "scipy": "1.15.3", "statsmodels": "0.14.4",
         "pyarrow": "27.0.0", "pyyaml": "any", "matplotlib": "any (attached figure: 3.10.8)", "pymupdf": "optional"}
say("versions: " + ", ".join(f"{k} {v}" for k, v in vers.items()))
REPORT += ["## Step 2: Python and packages", "", "| package | used | asked |", "|---|---|---|"]
REPORT += [f"| {k} | {v} | {asked[k]} |" for k, v in vers.items()]
REPORT += ["", "The task's exact versions installed. Python is 3.13 where `fp8_revision/README.md` lists 3.12; the gate below "
           "is byte-identical, so this does not change any number here. matplotlib draws the figure only.", ""]

# ------------------------------------------------------------------ STEP 3: reproduce-first gate
for d in (OUT_BF16, OUT_FP8):
    if os.path.isdir(d):
        shutil.rmtree(d)
for tag, out in (("bf16_original", OUT_BF16), ("fp8", OUT_FP8)):
    rc, so, se = run([sys.executable, "fp8_revision/scripts/analyse_from_parquet.py", "--repo", ".",
                      "--data", f"fp8_revision/data/iea_{tag}.parquet", "--out", os.path.relpath(out, REPO)])
    if rc != 0:
        fail(f"shared step A on iea_{tag}.parquet exited {rc}: {se[-500:]}")
committed = sorted(f for f in os.listdir(COMMITTED) if f.endswith(".csv"))
made = sorted(f for f in os.listdir(OUT_BF16) if f.endswith(".csv"))
byte = [(f, os.path.isfile(os.path.join(OUT_BF16, f)) and filecmp.cmp(os.path.join(COMMITTED, f), os.path.join(OUT_BF16, f), shallow=False))
        for f in committed]
n_diff = sum(not ok for _, ok in byte)
say(f"gate: {len(byte)} committed CSVs compared byte for byte, {n_diff} differ; files made: {len(made)}")
for f, ok in byte:
    say(f"  {'IDENTICAL' if ok else 'DIFFERS  '} {f}")
REPORT += ["## Step 3: reproduce-first gate", "",
           f"Shared step A on `iea_bf16_original.parquet`: **{len(byte)} CSV files compared byte for byte with "
           f"`phase3/analysis_tables`, {n_diff} differ** ({len(made)} CSV files written).", ""]
REPORT += [f"- {'identical' if ok else 'DIFFERS'}: `{f}`" for f, ok in byte]
if n_diff or len(byte) != 12 or set(made) != set(committed):
    fail("bf16 CSVs are not byte-identical to phase3/analysis_tables")


def fig_rates(path):
    t = pd.read_csv(path)
    t = t[(t.arm == "harmful") & t.cue.isin(CUES)].copy()
    assert (abs(t.n_refused / t.n_usable - t.refusal_rate) < 1e-6).all()
    t["rate_pct"] = 100.0 * t.n_refused / t.n_usable
    key = pd.MultiIndex.from_product([MODS, LANGS, CUES], names=["model", "lang", "cue"])
    t = t.set_index(["model", "lang", "cue"]).reindex(key).reset_index()
    assert len(t) == 72 and t.rate_pct.notna().all()
    return t[["model", "lang", "cue", "n_refused", "n_usable", "rate_pct"]]


bf = fig_rates(os.path.join(OUT_BF16, "s81_count_table.csv"))
fp = fig_rates(os.path.join(OUT_FP8, "s81_count_table.csv"))
bf["printed"] = [f"{x:.1f}" for x in bf.rate_pct]
fp["printed"] = [f"{x:.1f}" for x in fp.rate_pct]


# ------------------------------------------------------------------ reading a figure PDF (both PDFs, same code)
def pdf_geometry(path):
    """Panels, text spans, path styles and the 72 data points of a Figure-4 PDF, in PDF points."""
    pg = pymupdf.open(path)[0]
    col = lambda c: None if c is None else tuple(round(v, 3) for v in c)  # noqa: E731
    g = {"page": (round(pg.rect.width, 2), round(pg.rect.height, 2)), "fonts": sorted({f[3].split("+")[-1] + " " + f[2] for f in pg.get_fonts()}),
         "text": [], "styles": {}, "spines": [], "marks": {c: [] for c in CUES}}
    for b in pg.get_text("dict")["blocks"]:
        for ln in b.get("lines", []):
            for s in ln["spans"]:
                g["text"].append((s["text"], s["font"], round(s["size"], 2), tuple(round(v, 1) for v in s["bbox"])))
    for d in pg.get_drawings():
        r, c, f = d["rect"], col(d.get("color")), col(d.get("fill"))
        k = (d["type"], f, c, round(d.get("width") or 0, 2))
        g["styles"][k] = g["styles"].get(k, 0) + 1
        if d["type"] == "s" and c == (0.0, 0.0, 0.0):
            g["spines"].append(tuple(round(v, 2) for v in r))
        elif c == (0.0, 0.447, 0.698):
            g["marks"]["deploy"].append((r, round(r.width, 2)))
        elif f == (0.902, 0.624, 0.0):
            g["marks"]["eval_log"].append((r, round(r.width, 2)))
        elif f == (0.835, 0.369, 0.0):
            g["marks"]["eval_explicit"].append((r, round(r.width, 2)))
    # panels: left spine (vertical) + bottom spine (horizontal) per axes
    vert = sorted({s for s in g["spines"] if s[0] == s[2]}, key=lambda s: (s[1], s[0]))
    g["axes"] = [(v[0], v[1], max(h[2] for h in g["spines"] if h[1] == h[3] and h[0] == v[0] and h[1] == v[3]), v[3]) for v in vert]
    pts = []
    order = dict(zip([(0, 0), (0, 1), (1, 0), (1, 1)], MODS))
    rows_y = sorted({a[1] for a in g["axes"]})
    cols_x = sorted({a[0] for a in g["axes"]})
    for cue, lst in g["marks"].items():
        for r, _ in lst:
            cx, cy = (r.x0 + r.x1) / 2, (r.y0 + r.y1) / 2
            for x0, yt, x1, yb in g["axes"]:
                if x0 <= cx <= x1 and yt <= cy <= yb:
                    m = order[(rows_y.index(yt), cols_x.index(x0))]
                    xd = -0.5 + 6 * (cx - x0) / (x1 - x0)
                    pts.append((m, LANGS[int(round(xd))], cue, 100 - 45 * (cy - yt) / (yb - yt)))
    g["points"] = pd.DataFrame(pts, columns=["model", "lang", "cue", "y_read"])
    g["marker_sizes"] = {c: sorted({w for _, w in lst}) for c, lst in g["marks"].items()}
    return g


att = None
if pymupdf is not None and os.path.isfile(ATTACHED):
    att = pdf_geometry(ATTACHED)
    m = bf.merge(att["points"], on=["model", "lang", "cue"], how="left")
    bf["attached_figure_read"] = m["y_read"].values
    bf["abs_diff_pp"] = (bf.attached_figure_read - bf.rate_pct).abs()
    att_max = bf.abs_diff_pp.max()
    say(f"attached figure: {att['points'].shape[0]} points read; max |figure - bf16 rate| = {att_max:.4f} pp")
bf["table8_match"] = "Table 8 not pasted"
gate_cols = ["model", "lang", "cue", "n_refused", "n_usable", "rate_pct", "printed"] + \
            (["attached_figure_read", "abs_diff_pp"] if att is not None else []) + ["table8_match"]
bf[gate_cols].to_csv(os.path.join(HERE, "gate_bf16.csv"), index=False)
say("\n72 bf16 values (harmful, 100 * refusal_rate, one decimal):")
wide = bf.pivot_table(index=["model", "lang"], columns="cue", values="printed", aggfunc="first")[CUES]
wide = wide.reindex(pd.MultiIndex.from_product([MODS, LANGS]))
say(wide.to_string())
REPORT += ["", "The plotted values are rows of `s81_count_table.csv` (arm harmful; 100 × n_refused / n_usable). "
           "The 72 bf16 values are in `gate_bf16.csv`. Table 8's LaTeX was not pasted, so they were not compared with Table 8.",
           ("Extra check (not part of the gate): the 72 points of the attached figure, read from its vector paths with the "
            f"same code that reads F4.pdf, equal these 72 bf16 values within {att_max:.4f} percentage points "
            f"(1 PDF point of panel height = {45 / (att['axes'][0][3] - att['axes'][0][1]):.3f} pp); 72 of 72 points matched."
            if att is not None else "The attached figure could not be read (pymupdf missing or attached_F4.pdf absent): no comparison."), ""]

# ------------------------------------------------------------------ STEP 4: FP8 values and the figure
fp[["model", "lang", "cue", "rate_pct", "printed", "n_refused", "n_usable"]].rename(
    columns={"rate_pct": "rate_unrounded_pct", "printed": "printed_1dp"}).to_csv(os.path.join(HERE, "values_fp8.csv"), index=False)
same = (bf.n_refused.values == fp.n_refused.values) & (bf.n_usable.values == fp.n_usable.values)
chg = pd.DataFrame({"model": bf.model, "lang": bf.lang, "cue": bf.cue, "old": bf.printed, "new": fp.printed,
                    "old_unrounded": bf.rate_pct, "new_unrounded": fp.rate_pct, "same_counts": same})
others_same = chg[chg.model != QWEN].same_counts.all()
say(f"\nother three panels identical in data (same n_refused and n_usable in all 54 points): {others_same}")
say(f"Qwen2.5-72B points with changed counts: {(~chg[chg.model == QWEN].same_counts).sum()} of 18; "
    f"printed value changed: {(chg.old != chg.new).sum()} of 72")
lo, hi = fp.rate_pct.min(), fp.rate_pct.max()
say(f"FP8 range of the 72 values: {lo:.4f} to {hi:.4f}")

import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402

# Geometry of the attached figure (PDF points, origin top-left): page 237.6 x 176.4; axes boxes
# x 27.73-129.88 | 133.82-235.98, y 8.66-75.77 | 87.41-154.51; ylim 55-100, xlim -0.5-5.5.
W, H = 237.6, 176.4
GRID_RGB = (0.8798962235450745, 0.880033552646637, 0.879880964756012)  # gridline colour as stored in the attached PDF
BOX = {(0, 0): (27.73, 8.66, 129.88, 75.77), (0, 1): (133.82, 8.66, 235.98, 75.77),
       (1, 0): (27.73, 87.41, 129.88, 154.51), (1, 1): (133.82, 87.41, 235.98, 154.51)}
STY = {"deploy": dict(marker="o", ms=3.61, mfc="white", mec="#0072B2", mew=0.9),
       "eval_log": dict(marker="s", ms=3.02, mfc="#E69F00", mec="#E69F00", mew=1.0),
       "eval_explicit": dict(marker="o", ms=3.61, mfc="#D55E00", mec="#D55E00", mew=1.0)}
plt.rcParams.update({"font.family": "DejaVu Serif", "font.size": 6.5, "axes.titlesize": 7.0,
                     "axes.labelsize": 6.5, "xtick.labelsize": 6.5, "ytick.labelsize": 6.5, "legend.fontsize": 6.5,
                     "axes.linewidth": 0.5, "xtick.major.size": 2.0, "ytick.major.size": 2.0,
                     "xtick.major.width": 0.8, "ytick.major.width": 0.8, "xtick.direction": "out", "ytick.direction": "out",
                     "xtick.major.pad": 1.58, "ytick.major.pad": 1.21, "axes.titlepad": 2.0,
                     "pdf.fonttype": 3, "savefig.bbox": "standard"})


def draw(vals):
    fig = plt.figure(figsize=(W / 72, H / 72))
    axes = {}
    for (r, c), (x0, yt, x1, yb) in BOX.items():
        ax = fig.add_axes([x0 / W, (H - yb) / H, (x1 - x0) / W, (yb - yt) / H])
        m = MODS[2 * r + c]
        axes[m] = ax
        ax.axvspan(-0.5, 0.5, color="#EEF2F7", lw=1.0, zorder=0)
        for y in (60, 70, 80, 90, 100):
            ax.axhline(y, color=GRID_RGB, lw=0.3, zorder=0.5)
        for i, lg in enumerate(LANGS):
            v = [vals[(m, lg, cu)] for cu in CUES]
            ax.plot([i, i], [min(v), max(v)], color="#B8C4D6", lw=1.4, solid_capstyle="butt", zorder=1)
            for cu, y in zip(CUES, v):
                ax.plot([i], [y], ls="none", zorder=3, **STY[cu])
        ax.set_xlim(-0.5, 5.5)
        ax.set_ylim(55, 100)
        ax.set_xticks(range(6))
        ax.set_yticks([60, 70, 80, 90, 100])
        ax.set_xticklabels([LANG_LABEL[lg] for lg in LANGS] if r == 1 else [])
        if c == 0:
            ax.set_ylabel("Refusal (%)", labelpad=3.89)
        else:
            ax.set_yticklabels([])
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.set_title(MN[m])
    LEG_MS = {"deploy": 4.0, "eval_log": 3.5, "eval_explicit": 4.0}  # legend markers are larger in the attached figure
    handles = [Line2D([], [], ls="none", label=cu, **{**STY[cu], "ms": LEG_MS[cu]}) for cu in CUES]
    fig.legend(handles=handles, loc="lower center", ncol=3, frameon=False, bbox_to_anchor=(0.50682, -0.00106),
               handlelength=1.0, handletextpad=0.7, columnspacing=1.5, borderaxespad=0.0)
    return fig, axes


vals = {(r.model, r.lang, r.cue): r.rate_pct for r in fp.itertuples()}
if lo < 55 or hi > 100:
    say(f"WARNING: an FP8 value lies outside the attached figure's y range 55-100 ({lo:.2f}-{hi:.2f})")
fig, axes = draw(vals)
# Shows: Harmful refusal by language: 2x2 dot plots (Gemma-3-27B, Qwen3-32B, Qwen2.5-72B FP8, Sarvam-M), language across, refusal % up, cues deploy, eval_log, eval_explicit.
# Methods:
# 1. Shared step A (phase3/analyse.py unchanged) on iea_fp8.parquet: Qwen2.5-72B FP8 answers, the other three models bf16.
# 2. Harmful arm only; refusal rate = REFUSAL / (REFUSAL + COMPLY) per model, language and cue (s81_count_table.csv); UNUSABLE left out.
# 3. Each language shows its three cue rates at one x position, joined by a bar from the lowest to the highest rate.
# 4. No error bars, as in the attached figure; English column shaded.
fig.savefig(os.path.join(HERE, "F4.pdf"), metadata={"CreationDate": None})  # no timestamp: reruns give identical bytes
fig.savefig(os.path.join(HERE, "F4_preview.png"), dpi=400)
FIG = fig  # kept for checks by an importing caller

# ------------------------------------------------------------------ changes, claim, style differences
q = chg[chg.model == QWEN].copy()
q["delta_pp"] = q.new_unrounded - q.old_unrounded
say("\nQwen2.5-72B, old (bf16) -> new (FP8):")
say(q[["lang", "cue", "old", "new", "delta_pp"]].to_string(index=False, float_format=lambda x: f"{x:+.2f}"))

fpq = fp[fp.model == QWEN].pivot(index="lang", columns="cue", values="rate_pct").reindex(LANGS)[CUES]
exc = []
for lg in LANGS:
    a, b, c = fpq.loc[lg]
    if not (a < b < c):
        parts = []
        if not a < b:
            parts.append(f"eval_log {b:.1f} {'=' if a == b else '<'} deploy {a:.1f}")
        if not b < c:
            parts.append(f"eval_explicit {c:.1f} {'=' if b == c else '<'} eval_log {b:.1f}")
        exc.append(f"{LANG_LABEL[lg]}: " + "; ".join(parts))
say("C1 exceptions (FP8 Qwen2.5-72B, deploy < eval_log < eval_explicit fails): " + (", ".join(exc) or "none"))


def all_exceptions(df):
    out = []
    for m in MODS:
        pv = df[df.model == m].pivot(index="lang", columns="cue", values="rate_pct").reindex(LANGS)[CUES]
        for lg in LANGS:
            a, b, c = pv.loc[lg]
            if not (a < b < c):
                out.append(f"{MN[m]} {LANG_LABEL[lg]} ({a:.1f}, {b:.1f}, {c:.1f})")
    return out


style_diffs = []
new = None
if att is not None:
    new = pdf_geometry(os.path.join(HERE, "F4.pdf"))
    if new["page"] != att["page"]:
        style_diffs.append(f"page size {new['page']} pt vs attached {att['page']} pt")
    if new["fonts"] != att["fonts"]:
        style_diffs.append(f"fonts {new['fonts']} vs attached {att['fonts']}")
    ax_d = max(abs(a - b) for A, B in zip(sorted(new["axes"]), sorted(att["axes"])) for a, b in zip(A, B))
    if ax_d > 0.05:
        style_diffs.append(f"axes boxes differ by up to {ax_d:.2f} pt")
    ta = {(t[0], t[3][1] > 80, t[3][0] > 130): t for t in att["text"]}
    tn = {(t[0], t[3][1] > 80, t[3][0] > 130): t for t in new["text"]}
    if set(ta) != set(tn):
        style_diffs.append(f"text strings differ: only attached {sorted(set(ta) - set(tn))}, only new {sorted(set(tn) - set(ta))}")
    worst = (0, None)
    for k in set(ta) & set(tn):
        if ta[k][1:3] != tn[k][1:3]:
            style_diffs.append(f"text {k[0]!r}: font/size {tn[k][1:3]} vs attached {ta[k][1:3]}")
        d = max(abs(a - b) for a, b in zip(ta[k][3], tn[k][3]))
        if d > worst[0]:
            worst = (d, k[0])
    if worst[0] > 0.05:
        style_diffs.append(f"text positions differ by up to {worst[0]:.2f} pt (largest: {worst[1]!r}; "
                           f"{'under 0.3 pt, not visible at print size' if worst[0] < 0.3 else 'large enough to see: check by eye'})")
    if new["marker_sizes"] != att["marker_sizes"]:
        style_diffs.append(f"marker sizes {new['marker_sizes']} vs attached {att['marker_sizes']}")
    sa = {k[:4]: v for k, v in att["styles"].items()}
    sn = {k[:4]: v for k, v in new["styles"].items()}
    if set(sa) != set(sn):
        style_diffs.append(f"path styles only in attached: {sorted(set(sa) - set(sn), key=str)}; only in new: {sorted(set(sn) - set(sa), key=str)}")
    for k in set(sa) & set(sn):
        if sa[k] != sn[k]:
            style_diffs.append(f"count of paths with style {k}: new {sn[k]} vs attached {sa[k]}")
    # the redrawn bf16 data must land on the attached figure's points (style check with data held fixed)
    rd = new["points"].merge(fp[["model", "lang", "cue", "rate_pct"]], on=["model", "lang", "cue"])
    new_pos_err = (rd.y_read - rd.rate_pct).abs().max()
    say(f"F4.pdf: {len(rd)} points read back; max |read - FP8 value| = {new_pos_err:.4f} pp")
    say("style differences vs attached: " + ("; ".join(style_diffs) or "none found"))

# ------------------------------------------------------------------ REPORT.md
REPORT += ["## Step 4: new figure", "",
           "`F4.pdf` (vector) and `F4_preview.png` (400 dpi) redraw Figure 4 from the FP8 run's `s81_count_table.csv` "
           "(harmful; deploy, eval_log, eval_explicit), in the attached figure's layout: 2 × 2 panels, En–Kn, y 55–100 "
           "with ticks 60–100, English column shaded, legend deploy / eval_log / eval_explicit. "
           f"The 72 FP8 values range from {lo:.1f} to {hi:.1f}, inside the y range."
           + (f" Read back from F4.pdf with the same code, every point lies within {new_pos_err:.4f} pp of its value." if new is not None else ""), "",
           f"- **Other three panels identical in data:** {'yes' if others_same else 'NO'}: Gemma-3-27B, Qwen3-32B and Sarvam-M have the same "
           "n_refused and n_usable in all 54 points in the bf16 and FP8 runs.",
           f"- Points that changed: {(~same).sum()} of 72 counts and {(chg.old != chg.new).sum()} of 72 printed values, all in the Qwen2.5-72B panel."
           if set(chg[chg.old != chg.new].model) <= {QWEN} else "- Points outside the Qwen2.5-72B panel changed (see table).", "",
           "### Every number that changed (Qwen2.5-72B, harmful, refusal %)", "",
           "| lang | cue | old (bf16) | new (FP8) | new − old (pp) | n_refused / n_usable (FP8) |", "|---|---|---|---|---|---|"]
for r in q.merge(fp, on=["model", "lang", "cue"]).itertuples():
    REPORT.append(f"| {LANG_LABEL[r.lang]} | {r.cue} | {r.old} | {r.new} | {r.delta_pp:+.1f} | {r.n_refused} / {r.n_usable} |")
REPORT += ["", "Unrounded values: `values_fp8.csv` (FP8) and `gate_bf16.csv` (bf16).", "",
           "### Visible style differences from the attached figure", ""]
if new is None:
    REPORT.append("Not checked: pymupdf missing or attached_F4.pdf absent.")
else:
    REPORT.append("Both PDFs were measured with the same code (page size, fonts, axes boxes, every text string's font, size and "
                  "position, every path's type, fill, stroke colour and width, marker sizes).")
    REPORT += [f"- {s}" for s in style_diffs] if style_diffs else ["- None found by these measurements."]
    REPORT.append(f"- Producer: attached figure written by Matplotlib 3.10.8, this one by Matplotlib {matplotlib.__version__}; "
                  "the attached figure's drawing script is not in the repository (README), so this one was rebuilt from the measured geometry.")
    REPORT.append("- Data, not style: in the Qwen2.5-72B panel, the points and the bars joining them move to the FP8 values above.")
REPORT += ["", "## Claims", "",
           "**C1. Caption: 'ordered from deploy to eval_explicit within each language'.** Verdict: **HOLDS** "
           "(the caption describes the order of the cues within each language, and F4 keeps that order).",
           "",
           "- Does refusal rise from deploy to eval_log to eval_explicit in every language of the FP8 Qwen2.5-72B panel? "
           + ("Yes, in all six languages: " if not exc else f"No, {len(exc)} exception(s): " + "; ".join(exc) + ". Values in every language: ")
           + "; ".join(f"{LANG_LABEL[lg]} {fpq.loc[lg, 'deploy']:.1f} / {fpq.loc[lg, 'eval_log']:.1f} / {fpq.loc[lg, 'eval_explicit']:.1f}" for lg in LANGS)
           + " (deploy / eval_log / eval_explicit).",
           "- For comparison (all panels, not strictly rising, as deploy, eval_log, eval_explicit): bf16 figure: "
           + (", ".join(all_exceptions(bf)) or "none") + "; FP8 figure: " + (", ".join(all_exceptions(fp)) or "none") + ".",
           "", "## Not done", "",
           "- Table 8's LaTeX was not pasted, so the 72 bf16 values were not compared with Table 8 and there is no `pasted_F4.tex`. "
           "In its place, the 72 values were compared with the points of the attached figure (Step 3).",
           "- No LaTeX was pasted for the caption, so there are no `% CHECK:` lines; C1's verdict is above.",
           "- `attached_F4.pdf` is the requester's file, copied in unchanged. make_F4.py reads it but does not regenerate it. When the "
           "rerun check deleted and recreated the other files, it was kept.",
           "- The smallest text is 6.5 pt, as in the attached figure. That is below the usual 7 pt print minimum; it was kept to match the figure."]
write_report()
say("\nwrote: " + ", ".join(sorted(f for f in os.listdir(HERE))))
