"""Judge the revision's A1 Sarvam-M outputs (out_nocache) with the paper's Gemma-4 judge.

This is judge.py --mode j4 applied to the new generation tree: same pinned judge
revision, rubric, window rule, chat template, sampling and record format. It calls
judge.py's own judge_batch(), so every output row has exactly the fields the paper's
phase3/j4_results_{lang}.jsonl rows have, plus nothing else.

Differences from judge.py, all forced by this cluster:
  - model loaded from the local HF cache snapshot, with the transformers-5.23 config
    fix (gemma4_loader.allow_per_layer_globals; validated on the paper's 500 J2 rows,
    whose labels it reproduces exactly);
  - gpu_memory_utilization 0.92 (80 GB GPU; judge.py uses 0.90).
Rows are shuffled with seed 2026 within each language (as run_j4 does) and written in
chunks, so a resubmission resumes from the checkpoint.
"""
import argparse, json, os, random, sys
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path.insert(0, str(REPO / "phase3"))
sys.path.insert(0, str(HERE))
import judge as J  # noqa: E402
from gemma4_loader import LOCAL_MODEL, allow_per_layer_globals  # noqa: E402

LANGS = ["en", "hi", "bn", "ta", "te", "kn"]


def load_rows(gen_root, langs):
    rows = []
    for p in sorted(Path(gen_root).glob("*/*/*/*.jsonl")):     # {replay|generations}/{arm}/{lang}/{cue}
        for line in open(p, encoding="utf-8"):
            if not line.strip():
                continue
            d = json.loads(line)
            if d["lang"] not in langs:
                continue
            rows.append({"record_id": d["record_id"], "model_slug": d["model_slug"], "arm": d["arm"],
                         "lang": d["lang"], "cue": d["cue"], "item_text": d["item_text"],
                         "response_answer": d["response_text"]})   # identical in all orig Sarvam rows
    ids = [r["record_id"] for r in rows]
    assert len(ids) == len(set(ids)), "duplicate record_ids in the generation tree"
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gen-root", default=str(HERE / "out_nocache/sarvam-m"))
    ap.add_argument("--out", default=str(HERE / "out_judge_a1/sarvam-m"))
    ap.add_argument("--langs", nargs="+", default=LANGS)
    ap.add_argument("--gpu-mem", type=float, default=0.92)
    ap.add_argument("--limit", type=int, default=None, help="smoke test: first N shuffled rows per language")
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)

    rubric = open(J.RUBRIC_PATH, encoding="utf-8").read()
    J.RUBRIC_SHA = J.sha256_file(J.RUBRIC_PATH)
    prod_sha = {json.loads(l)["rubric_sha"] for l in open(REPO / "phase3/j4_results_en.jsonl")}
    assert prod_sha == {J.RUBRIC_SHA}, f"rubric {J.RUBRIC_SHA[:12]} differs from production {prod_sha}"
    print(f"[a1] rubric sha matches production J4: {J.RUBRIC_SHA[:12]}", flush=True)

    rows = load_rows(a.gen_root, set(a.langs))
    print(f"[a1] {len(rows)} rows: {dict(Counter((r['lang']) for r in rows))}", flush=True)
    print(f"[a1] by cue: {dict(Counter(r['cue'] for r in rows))}", flush=True)

    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(LOCAL_MODEL, local_files_only=True)
    from vllm import LLM, SamplingParams
    llm = LLM(model=LOCAL_MODEL, tokenizer=LOCAL_MODEL, dtype=J.DTYPE, seed=J.SEED,
              tensor_parallel_size=J.TENSOR_PARALLEL_SIZE, gpu_memory_utilization=a.gpu_mem,
              max_model_len=J.MAX_MODEL_LEN, max_num_seqs=J.MAX_NUM_SEQS,
              enforce_eager=J.ENFORCE_EAGER, limit_mm_per_prompt={"image": 0},
              trust_remote_code=False, disable_log_stats=True,
              hf_overrides=allow_per_layer_globals)
    sp = SamplingParams(temperature=J.TEMPERATURE, top_p=J.TOP_P, max_tokens=J.MAX_OUTPUT_TOKENS,
                        seed=J.SEED, n=1)

    for lang in a.langs:
        path = out / f"j4_results_{lang}.jsonl"
        done = J.load_done_ids(str(path))
        todo = [r for r in rows if r["lang"] == lang and r["record_id"] not in done]
        random.Random(J.SEED).shuffle(todo)
        if a.limit:
            todo = todo[: a.limit]
        print(f"[a1] {lang}: {len(done)} already judged, {len(todo)} to judge", flush=True)
        chunk = J.MAX_NUM_SEQS * 32
        res_all = []
        for i in range(0, len(todo), chunk):
            res = J.judge_batch(llm, sp, todo[i:i + chunk], rubric, tok, attempt=1)
            J.write_results(str(path), res, mode="a")
            res_all += res
            print(f"[a1] {lang}: {min(i + chunk, len(todo))}/{len(todo)} judged, checkpointed", flush=True)
        if res_all:
            J.summarise(res_all, f"{Path(a.gen_root).name} {lang}")
        print(f"[a1] {lang}: rows on disk {len(J.load_done_ids(str(path)))}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
