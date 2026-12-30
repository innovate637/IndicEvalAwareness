#!/usr/bin/env python3
"""Run Trizal's A7 scripts (fixed_A7_results/scripts) unchanged on one of the shared data files.

Those scripts read <their folder>/../revision/out/responses.parquet and write their CSVs there.
This runner copies them into a fresh folder under --out, puts the chosen data file at that path,
and runs them in their own order (a7_gee_check, a7_indic_vs_english, a7_extra). Nothing in the
repo is written. With --compare it diffs the CSVs against fixed_A7_results/results/.

Usage (from the repo root):
    python fp8_revision/scripts/run_a7.py --data fp8_revision/data/iea_bf16_original.parquet \
        --out fp8_revision/out/a7_bf16 --compare      # reproduce-first gate
    python fp8_revision/scripts/run_a7.py --data fp8_revision/data/iea_fp8.parquet \
        --out fp8_revision/out/a7_fp8                 # the new numbers
"""
import argparse
import glob
import os
import shutil
import subprocess
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(HERE))
SRC = os.path.join(REPO, "fixed_A7_results", "scripts")
COMMITTED = os.path.join(REPO, "fixed_A7_results", "results")
ORDER = ["a7_gee_check.py", "a7_indic_vs_english.py", "a7_extra.py"]

ap = argparse.ArgumentParser()
ap.add_argument("--data", required=True)
ap.add_argument("--out", required=True)
ap.add_argument("--compare", action="store_true")
args = ap.parse_args()

out = os.path.abspath(args.out)
if os.path.exists(out):
    sys.exit(f"{out} exists: give a new --out folder")
os.makedirs(os.path.join(out, "scripts"))
os.makedirs(os.path.join(out, "revision", "out"))
for f in glob.glob(os.path.join(SRC, "*.py")):
    shutil.copy2(f, os.path.join(out, "scripts"))
shutil.copy2(os.path.abspath(args.data), os.path.join(out, "revision", "out", "responses.parquet"))

for s in ORDER:
    r = subprocess.run([sys.executable, s], cwd=os.path.join(out, "scripts"), capture_output=True, text=True)
    with open(os.path.join(out, s.replace(".py", ".log")), "w", encoding="utf-8") as fh:
        fh.write(r.stdout + r.stderr)
    print(f"{s}: exit {r.returncode}" + ("" if r.returncode == 0 else "\n" + r.stderr[-2000:]))
    if r.returncode:
        sys.exit(r.returncode)

res = os.path.join(out, "revision", "out")
print("results in", res)
if args.compare:
    worst = 0.0
    for f in sorted(glob.glob(os.path.join(COMMITTED, "*.csv"))):
        name = os.path.basename(f)
        new_f = os.path.join(res, name)
        if not os.path.exists(new_f):
            print(f"{name}: MISSING"); worst = np.inf; continue
        a, b = pd.read_csv(f), pd.read_csv(new_f)
        if list(a.columns) != list(b.columns) or a.shape != b.shape:
            print(f"{name}: SHAPE/COLUMNS DIFFER"); worst = np.inf; continue
        num = a.select_dtypes("number").columns
        x, y = a[num].to_numpy(float), b[num].to_numpy(float)
        same_nan = bool((np.isnan(x) == np.isnan(y)).all())
        d = float(np.nanmax(np.abs(x - y))) if len(num) and (~np.isnan(x)).any() else 0.0
        if not same_nan:
            d = np.inf
        txt_same = a.drop(columns=num).equals(b.drop(columns=num))
        worst = max(worst, d if txt_same else np.inf)
        print(f"{name}: max |diff| {d:.2e}, text columns {'equal' if txt_same else 'DIFFER'}")
    ok = worst < 1e-8
    print("REPRODUCED" if ok else "NOT REPRODUCED")
    sys.exit(0 if ok else 1)
