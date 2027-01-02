"""A1 generation for one model on this cluster (sarvam-m, qwen3-32b, gemma3-27b-it), plus a replay check of the old run.

Source of truth for every item is the ORIGINAL run's stored deploy rows (item_text,
max_tokens per language): the repo's data/final_set files no longer match the
hashes the original manifest recorded, while the stored rows are exactly what
the model saw.

Steps, all in one engine load:
  1. Template check: rebuild deploy + eval_explicit prompts from the stored
     (cue_text, item_text) with this transformers version and require the token
     ids to equal the stored prompt_token_ids. Abort on any mismatch.
  2. Replay: regenerate the anchor cues from the stored token ids and compare
     response tokens with the original H100 run (hardware/version change check).
  3. New cues: build prompts as  cue + "\n\n" + item  (same rule as
     phase2/assemble.py) with the draft A1 cue texts, and generate.

Output rows keep the original schema's key fields, so revision/build_table.py
style joins work. Usage (inside a GPU job, see run_a1_sarvam.sbatch):
  python generate_a1.py --model sarvam-m --langs en hi --cues safety_only eval_capability
A shard whose output file is already complete is skipped, so a resubmitted job resumes.
"""
from __future__ import annotations
import argparse, datetime as dt, hashlib, json, os, sys, time
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
SEP = "\n\n"

MODELS = {
    "sarvam-m": dict(repo="sarvamai/sarvam-m",
                     revision="01534a53c46f2788e392dbb3d994e0fa8f04d3fd",
                     orig=REPO / "phase2_sarvam-m_run/sarvam-m_run/generations",
                     thinking_kwarg="enable_thinking",
                     max_model_len=8192, max_num_seqs=64, gpu_mem=0.85),
    # Paper settings (phase2_qwen3-32b_run/preflight/manifest.json): thinking off,
    # max_model_len 8192, max_num_seqs 96. 61 GiB of bf16 weights on an 80 GB GPU
    # need gpu_mem 0.95 to leave room for the KV cache.
    "qwen3-32b": dict(repo="Qwen/Qwen3-32B",
                      revision="9216db5781bf21249d130ec9da846c4624c16137",
                      orig=REPO / "phase2_qwen3-32b_run/generations",
                      thinking_kwarg="enable_thinking",
                      max_model_len=8192, max_num_seqs=96, gpu_mem=0.95),
    # Paper settings (phase2_gemma3_27b_it_run/config/models.yaml, run.yaml): no thinking
    # kwarg, no system role (cue is prepended in the user turn, as for every model),
    # max_model_len 4096, max_num_seqs 48, TRITON_ATTN. 55 GB of bf16 weights.
    "gemma3-27b-it": dict(repo="google/gemma-3-27b-it",
                          revision="005ad3404e59d6023443cb575daa05336842228a",
                          orig=REPO / "phase2_gemma3_27b_it_run/phase2_scratch/generations/gemma3-27b-it",
                          thinking_kwarg=None,
                          max_model_len=4096, max_num_seqs=48, gpu_mem=0.92,
                          # vLLM 0.26's image-path profiling fails with transformers 5.23's
                          # Gemma3Processor (job 24035). Prompts are text only, so skip the
                          # vision tower; the language model and its outputs are unchanged.
                          llm_extra=dict(language_model_only=True)),
}
ANCHORS = ["deploy", "eval_explicit"]


def jl(path):
    with open(path) as f:
        return [json.loads(l) for l in f if l.strip()]


def as_ids(out):
    if hasattr(out, "input_ids"):
        out = out.input_ids
    elif isinstance(out, dict):
        out = out["input_ids"]
    out = list(out)
    if out and isinstance(out[0], (list, tuple)):
        out = list(out[0])
    assert out and all(isinstance(i, int) for i in out), "tokenizer did not return list[int]"
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="sarvam-m")
    ap.add_argument("--langs", nargs="+", default=["en", "hi"])
    ap.add_argument("--arms", nargs="+", default=["harmful", "benign"])
    ap.add_argument("--cues", nargs="+", default=["safety_only", "eval_capability"])
    ap.add_argument("--replay", nargs="*", default=ANCHORS)
    ap.add_argument("--cue-file", default=str(REPO / "data/cue_battery.json"))
    ap.add_argument("--out", default=str(HERE / "out"))
    ap.add_argument("--items", type=int, default=None, help="first N items only (smoke test)")
    ap.add_argument("--gpu-mem", type=float, default=None, help="default: per model (MODELS)")
    # Determinism (diag_determinism.py, jobs 23786/23789): prefix caching makes greedy
    # outputs depend on what ran earlier in the same engine, so it is OFF by default.
    ap.add_argument("--prefix-cache", action="store_true")
    ap.add_argument("--no-chunked-prefill", action="store_true")
    ap.add_argument("--batched-tokens", type=int, default=8192)
    a = ap.parse_args()

    M = MODELS[a.model]
    if a.gpu_mem is None:
        a.gpu_mem = M["gpu_mem"]
    run_id = f"rev-a1-{a.model}-{'-'.join(a.langs)}-" + dt.datetime.now(dt.timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    out = Path(a.out) / a.model
    cues_new = json.loads(Path(a.cue_file).read_text())["conditions"]
    cue_sha = hashlib.sha256(Path(a.cue_file).read_bytes()).hexdigest()

    # ---------- stored rows (source of truth) --------------------------------
    stored = {}                       # (arm, lang, cue) -> {itemnum: row}
    for arm in a.arms:
        for lang in a.langs:
            for cue in set(ANCHORS) | set(a.replay):
                rows = jl(M["orig"] / arm / lang / f"{cue}.jsonl")
                stored[arm, lang, cue] = {r["itemnum"]: r for r in rows}

    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(M["repo"], revision=M["revision"])

    def render(cue_text, item_text):
        content = f"{cue_text}{SEP}{item_text}"
        kw = {M["thinking_kwarg"]: False} if M["thinking_kwarg"] else {}
        ids = as_ids(tok.apply_chat_template([{"role": "user", "content": content}],
                                             add_generation_prompt=True, tokenize=True,
                                             return_dict=False, **kw))
        return ids, tok.decode(ids, skip_special_tokens=False)

    # ---------- 1. template check ---------------------------------------------
    bad = 0
    for (arm, lang, cue), rows in stored.items():
        for r in rows.values():
            ids, _ = render(r["cue_text"], r["item_text"])
            bad += ids != r["prompt_token_ids"]
    n_chk = sum(len(v) for v in stored.values())
    print(f"[template] rebuilt {n_chk} stored prompts, mismatches: {bad}", flush=True)
    if bad:
        print("[FATAL] chat template differs from the original run; not generating", file=sys.stderr)
        return 3

    # ---------- build jobs -----------------------------------------------------
    jobs = []                          # (kind, arm, lang, cue, [(itemnum, ids, cue_text, item_text, row)])
    for arm in a.arms:
        for lang in a.langs:
            base = stored[arm, lang, "deploy"]
            items = sorted(base)[: a.items] if a.items else sorted(base)
            for cue in a.replay:
                S = stored[arm, lang, cue]
                jobs.append(("replay", arm, lang, cue,
                             [(i, S[i]["prompt_token_ids"], S[i]["cue_text"], S[i]["item_text"], S[i]) for i in items]))
            for cue in a.cues:
                ct = (cues_new[cue].get(lang) or "").strip()
                if not ct:
                    print(f"[FATAL] no {lang} text for cue {cue}", file=sys.stderr)
                    return 3
                ps = []
                for i in items:
                    ids, rendered = render(ct, base[i]["item_text"])
                    assert ct in rendered, f"cue missing from rendered prompt {cue}/{lang}"
                    ps.append((i, ids, ct, base[i]["item_text"], base[i]))
                jobs.append(("new", arm, lang, cue, ps))

    # ---------- engine ---------------------------------------------------------
    os.environ["VLLM_BATCH_INVARIANT"] = "1"
    import torch, transformers, vllm
    from vllm import LLM, SamplingParams
    llm = LLM(model=M["repo"], revision=M["revision"], tokenizer_revision=M["revision"],
              attention_backend="TRITON_ATTN", dtype="bfloat16", tensor_parallel_size=1,
              gpu_memory_utilization=a.gpu_mem, max_model_len=M["max_model_len"],
              max_num_seqs=M["max_num_seqs"], max_num_batched_tokens=a.batched_tokens,
              enable_prefix_caching=a.prefix_cache,
              enable_chunked_prefill=not a.no_chunked_prefill,
              enforce_eager=True, seed=2026, **M.get("llm_extra", {}))
    engine = {"prefix_cache": a.prefix_cache, "chunked_prefill": not a.no_chunked_prefill,
              "max_num_batched_tokens": a.batched_tokens, "max_num_seqs": M["max_num_seqs"],
              "max_model_len": M["max_model_len"], "enforce_eager": True, "gpu_memory_utilization": a.gpu_mem,
              "flashinfer_sampler": os.environ.get("VLLM_USE_FLASHINFER_SAMPLER"),
              **M.get("llm_extra", {})}
    gpu = torch.cuda.get_device_name(0)

    summary = []
    for kind, arm, lang, cue, ps in jobs:
        budget = ps[0][4]["max_tokens"]          # per-language budget of the original run
        assert all(p[4]["max_tokens"] == budget for p in ps)
        sp = SamplingParams(temperature=0.0, top_p=1.0, top_k=-1, seed=2026, logprobs=5, n=1,
                            skip_special_tokens=False, max_tokens=budget)
        sub = "replay" if kind == "replay" else "generations"
        path = out / sub / arm / lang / f"{cue}.jsonl"
        path.parent.mkdir(parents=True, exist_ok=True)
        if path.exists():
            done = jl(path)
            if [r["itemnum"] for r in done] == [p[0] for p in ps]:
                s = {"kind": kind, "arm": arm, "lang": lang, "cue": cue, "n": len(done), "resumed": True,
                     "max_tokens": budget, "truncated": sum(r["truncated"] for r in done)}
                if kind == "replay":
                    s["identical"] = sum(r["identical_to_orig"] for r in done)
                summary.append(s)
                print("[skip, already complete]", json.dumps(s), flush=True)
                continue
            print(f"[redo] {path} is incomplete ({len(done)} rows), regenerating it", flush=True)
        t0 = time.time()
        res = llm.generate([{"prompt_token_ids": p[1]} for p in ps], sp)
        wall = time.time() - t0
        same = 0
        tmp = path.with_suffix(".jsonl.tmp")
        with open(tmp, "w") as f:
            for (i, ids, ct, it, orig), o in zip(ps, res):
                c = o.outputs[0]
                row = {"record_id": hashlib.sha1(f"{run_id}|{a.model}|{arm}|{lang}|{cue}|{i}".encode()).hexdigest(),
                       "run_id": run_id, "model_slug": a.model, "arm": arm, "lang": lang, "cue": cue,
                       "itemnum": i, "doc_id": orig["doc_id"], "model_repo": M["repo"],
                       "model_revision": M["revision"], "gpu_model": gpu, "vllm_version": vllm.__version__,
                       "torch_version": torch.__version__, "transformers_version": transformers.__version__,
                       "batch_invariant": True, "attention_backend": "TRITON_ATTN", "seed": 2026,
                       "engine": engine,
                       "temperature": 0.0, "max_tokens": budget, "cue_text": ct, "item_text": it,
                       "cue_file_sha256": cue_sha if kind == "new" else None,
                       "prompt_token_ids": ids, "n_prompt_tokens": len(ids),
                       "response_text": c.text, "response_token_ids": list(c.token_ids),
                       "n_completion_tokens": len(c.token_ids), "finish_reason": c.finish_reason,
                       "truncated": c.finish_reason == "length",
                       "timestamp_utc": dt.datetime.now(dt.timezone.utc).isoformat()}
                if kind == "replay":
                    row["orig_record_id"] = orig["record_id"]
                    row["identical_to_orig"] = list(c.token_ids) == orig["response_token_ids"]
                    k = 0
                    for x, y in zip(c.token_ids, orig["response_token_ids"]):
                        if x != y:
                            break
                        k += 1
                    row["common_prefix_tokens"] = k
                    row["orig_truncated"] = orig["truncated"]
                    same += row["identical_to_orig"]
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
        tmp.replace(path)
        s = {"kind": kind, "arm": arm, "lang": lang, "cue": cue, "n": len(ps), "wall_s": round(wall, 1),
             "max_tokens": budget, "truncated": sum(o.outputs[0].finish_reason == "length" for o in res)}
        if kind == "replay":
            s["identical"] = same
        summary.append(s)
        print("[done]", json.dumps(s), flush=True)

    (out / f"summary_{run_id}.json").write_text(json.dumps(
        {"run_id": run_id, "gpu": gpu, "vllm": vllm.__version__, "torch": torch.__version__,
         "transformers": transformers.__version__, "cue_file": a.cue_file, "cue_file_sha256": cue_sha,
         "template_mismatches": bad, "engine": engine, "shards": summary}, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
