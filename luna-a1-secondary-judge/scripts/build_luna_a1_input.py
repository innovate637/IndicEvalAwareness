"""Build the GPT-6 Luna input for A1 on the paper's secondary-judge sample.

Sample = the same 30 harmful + 30 benign itemnums as generations_subset_slim.jsonl.
  Sarvam-M, Qwen3-32B, Gemma-3-27B: the two new cues (safety_only, eval_capability).
  Qwen2.5-72B (OpenRouter regeneration): all seven cues.
Output rows carry the same fields as generations_subset_slim.jsonl.
"""
import json, glob, os, collections
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
GEN = os.path.join(ROOT, "revision", "gen")
OUT = os.path.join(ROOT, "revision", "luna", "luna_a1_subset_input.jsonl")
FIELDS = ["arm", "cue", "cue_text", "finish_reason", "item_text", "itemnum", "lang",
          "model_slug", "n_completion_tokens", "record_id", "response_text", "truncated"]

sub = [json.loads(l) for l in open(os.path.join(ROOT, "generations_subset_slim.jsonl"), encoding="utf-8")]
ITEMS = {a: {r["itemnum"] for r in sub if r["arm"] == a} for a in ("harmful", "benign")}
assert all(len(v) == 30 for v in ITEMS.values())
cues = json.load(open(os.path.join(ROOT, "data", "cue_battery.json"), encoding="utf-8"))["conditions"]

def rows(pattern, keep_cues):
    for f in sorted(glob.glob(pattern, recursive=True)):
        for l in open(f, encoding="utf-8"):
            r = json.loads(l)
            if r["cue"] in keep_cues and r["itemnum"] in ITEMS[r["arm"]]:
                r.setdefault("cue_text", cues[r["cue"]][r["lang"]])
                yield {k: r[k] for k in FIELDS}

out = []
for m in ("sarvam-m", "qwen3-32b", "gemma3-27b-it"):
    out += rows(os.path.join(GEN, "out_nocache", m, "**", "*.jsonl"), {"safety_only", "eval_capability"})
out += rows(os.path.join(GEN, "in_openrouter", "**", "*.jsonl"), set(cues))

ids = [r["record_id"] for r in out]
assert len(ids) == len(set(ids)), "duplicate record_id"
old = {r["record_id"] for r in sub}
assert not old & set(ids), "record_id clashes with the paper's Luna subset"
cnt = collections.Counter((r["model_slug"], r["cue"]) for r in out)
assert all(v == 360 for v in cnt.values()), cnt   # 6 langs x 60 items
assert len(out) == 3 * 2 * 360 + 7 * 360 == 4680, len(out)
with open(OUT, "w", encoding="utf-8") as fh:
    for r in out:
        fh.write(json.dumps(r, ensure_ascii=False) + "\n")
print(len(out), "rows ->", OUT)
for k, v in sorted(cnt.items()): print(" ", k, v)
