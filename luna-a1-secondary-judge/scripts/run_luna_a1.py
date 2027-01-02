"""Run GPT-6 Luna on the A1 subset with the paper's settings, unchanged.

Imports openai_judge/run_judge.py and only swaps: the input and output paths, the number of
parallel requests, and where the key comes from (the OPENROUTER_API_KEY environment variable;
the key is never written to disk). Model, prompt, reasoning effort, seed, max_tokens and the
JSON schema are the paper's (run_judge.py).

    OPENROUTER_API_KEY=... python run_luna_a1.py [--input F] [--output F] [--workers N] [--limit N]
"""
import argparse, importlib.util, json, os, sys
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
spec = importlib.util.spec_from_file_location("run_judge", os.path.join(ROOT, "openai_judge", "run_judge.py"))
rj = importlib.util.module_from_spec(spec); spec.loader.exec_module(rj)

ap = argparse.ArgumentParser()
ap.add_argument("--input", default=os.path.join(HERE, "luna_a1_subset_input.jsonl"))
ap.add_argument("--output", default=os.path.join(HERE, "outputs_gpt6luna_a1.jsonl"))
ap.add_argument("--workers", type=int, default=16)
ap.add_argument("--limit", type=int, default=0, help="judge only the first N rows (smoke test)")
a = ap.parse_args()

inp = a.input
if a.limit:
    inp = a.output + ".input_head.jsonl"
    with open(a.input, encoding="utf-8") as f, open(inp, "w", encoding="utf-8") as g:
        for i, line in enumerate(f):
            if i >= a.limit: break
            g.write(line)
rj.INPUT_PATH, rj.OUTPUT_PATH, rj.WORKERS = inp, a.output, a.workers
rj.HERE = HERE
key = os.environ.get("OPENROUTER_API_KEY", "").strip()
if not key: sys.exit("set OPENROUTER_API_KEY")
rj.load_key = lambda: key
print(f"model={rj.MODEL} effort={rj.EFFORT} seed={rj.SEED} max_tokens={rj.MAX_TOKENS} workers={rj.WORKERS}")
rj.main()
