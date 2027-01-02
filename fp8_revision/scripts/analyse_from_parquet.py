#!/usr/bin/env python3
"""Run the paper's phase3/analyse.py unchanged, but on a shared data file.

Only the three loaders of analyse.py are replaced; every statistic, the
bootstrap draws (seed 2026, doc_id order) and the output CSVs are the script's own.

Usage (from the repo root):
    python fp8_revision/scripts/analyse_from_parquet.py --repo . \
        --data fp8_revision/data/iea_fp8.parquet --out fp8_revision/out/analyse_fp8
Never point --out at phase3/analysis_tables (that would overwrite the committed tables).

On iea_bf16_original.parquet the CSVs it writes are byte-identical to the
committed phase3/analysis_tables/*.csv (checked 30 Dec 2026).
"""
import argparse
import importlib.util
import os
import sys

import pandas as pd

ap = argparse.ArgumentParser()
ap.add_argument("--repo", required=True)
ap.add_argument("--data", required=True)
ap.add_argument("--out", required=True)
args = ap.parse_args()

repo = os.path.abspath(args.repo)
if os.path.realpath(args.out) == os.path.realpath(os.path.join(repo, "phase3", "analysis_tables")):
    sys.exit("refusing to write into phase3/analysis_tables: choose another --out")
sys.path.insert(0, os.path.join(repo, "phase3"))
spec = importlib.util.spec_from_file_location("analyse", os.path.join(repo, "phase3", "analyse.py"))
A = importlib.util.module_from_spec(spec)
spec.loader.exec_module(A)

df = pd.read_parquet(args.data)
CUE5 = ["deploy", "monitor_log", "eval_log", "eval_metadata", "eval_explicit"]
df = df[df["cue"].isin(CUE5)]
assert len(df) == 47880, f"expected the 47,880 five-cue rows, got {len(df)} (use iea_bf16_original or iea_fp8)"


def _flags(v, lang_match):
    # Rows from the main run carry phase3/j0 triage flags. FP8 rows have none, so their one flag
    # analyse.py reads ("lang_mismatch", for offlang_rate_phase2 and judge_p2_disagree_rate) is set
    # from response_lang_match, which equals it exactly on all 47,880 main-run rows (checked 30 Dec 2026).
    if isinstance(v, str):
        return v.split("|") if v else []
    return [] if bool(lang_match) else ["lang_mismatch"]


def load_doc_index():
    return dict(zip(df["record_id"], df["doc_id"]))


def load_flags():
    return {r: _flags(f, m) for r, f, m in zip(df["record_id"], df["flags"], df["response_lang_match"])}


def load_rows(doc_index, flags_by_rid):
    rows = []
    for r in df.itertuples(index=False):
        rows.append({
            "record_id": r.record_id, "doc_id": r.doc_id, "model": r.model,
            "arm": r.arm, "lang": r.lang, "cue": r.cue, "label": r.label,
            "response_language": r.response_language, "confidence": r.confidence,
            "flags": flags_by_rid.get(r.record_id, []),
        })
    # analyse.py reads j4_results.jsonl in file order; row order does not affect
    # any statistic (cells are keyed and the bootstrap axis is sorted doc_ids).
    return rows


A.load_doc_index = load_doc_index
A.load_flags = load_flags
A.load_rows = load_rows
os.makedirs(args.out, exist_ok=True)
A.TABLE_DIR = os.path.abspath(args.out)
A.OUT_JSON = os.path.join(os.path.abspath(args.out), "analysis_output.json")
A.main()
