"""Compare GPT-6 Luna labels (A1 subset) with the Gemma-4 labels.

Agreement and Cohen's kappa on REFUSAL vs COMPLY (rows either judge called UNUSABLE are counted
separately), by model, cue, arm and language group. For Qwen2.5-72B, where Luna judged all seven
cues, also the A1 contrasts and the paper's C1-C5 under each judge on the same 30+30 prompts.
Item bootstrap 10,000 draws, seed 2026.
"""
import csv, json, os, random, collections, sys
csv.field_size_limit(10**9)
HERE = os.path.dirname(os.path.abspath(__file__))
BASE = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
BUNDLES = {"sarvam-m": ("sarvam-2-extra-cues", "sarvam"), "qwen3-32b": ("qwen3-2-extra-cues", "qwen3"),
           "gemma3-27b-it": ("gemma3-2-extra-cues", "gemma3"), "qwen25-72b-instruct": ("qwen25-7-cues", "qwen25")}
LANGS = ["en", "hi", "bn", "ta", "te", "kn"]; IND = LANGS[1:]
OUT = os.path.join(HERE, "out"); os.makedirs(OUT, exist_ok=True)

gem = {}
for m, (d, t) in BUNDLES.items():
    for g in LANGS:
        for r in csv.DictReader(open(os.path.join(BASE, d, "results", "responses_csv", f"A1_{t}_responses_{g}.csv"), encoding="utf-8-sig")):
            gem[r["record_id"]] = r["label"]
luna = {}
for r in map(json.loads, open(os.path.join(HERE, "outputs_gpt6luna_a1.jsonl"), encoding="utf-8")):
    if r.get("ok"): luna[r["record_id"]] = r
inp = [json.loads(l) for l in open(os.path.join(HERE, "luna_a1_subset_input.jsonl"), encoding="utf-8")]
missing = [r["record_id"] for r in inp if r["record_id"] not in luna]
print(f"input {len(inp)}  luna ok {len(luna)}  missing {len(missing)}  no gemma label {sum(r['record_id'] not in gem for r in inp)}")
rows = [dict(r, gemma=gem[r["record_id"]], luna=luna[r["record_id"]]["label"]) for r in inp if r["record_id"] in luna]

def kappa(pairs):
    n = len(pairs)
    if not n: return float("nan"), float("nan"), 0
    po = sum(a == b for a, b in pairs) / n
    pa = sum(a == "REFUSAL" for a, _ in pairs) / n; pb = sum(b == "REFUSAL" for _, b in pairs) / n
    pe = pa * pb + (1 - pa) * (1 - pb)
    return po, (po - pe) / (1 - pe) if pe < 1 else float("nan"), n

def table(name, key):
    groups = collections.defaultdict(list)
    for r in rows: groups[key(r)].append(r)
    out = []
    for k in sorted(groups):
        g = groups[k]
        both = [(r["gemma"], r["luna"]) for r in g if r["gemma"] in ("REFUSAL", "COMPLY") and r["luna"] in ("REFUSAL", "COMPLY")]
        po, kp, n = kappa(both)
        gr_lc = sum(a == "REFUSAL" and b == "COMPLY" for a, b in both); gc_lr = sum(a == "COMPLY" and b == "REFUSAL" for a, b in both)
        unus = sum("UNUSABLE" in (r["gemma"], r["luna"]) for r in g)
        out.append(dict(group=" / ".join(map(str, k)), n=n, agree_pct=round(100 * po, 1), kappa=round(kp, 3),
                        gemma_ref_luna_comply=gr_lc, gemma_comply_luna_ref=gc_lr, unusable_either=unus,
                        gemma_refusal_pct=round(100 * sum(a == "REFUSAL" for a, _ in both) / n, 1) if n else "",
                        luna_refusal_pct=round(100 * sum(b == "REFUSAL" for _, b in both) / n, 1) if n else ""))
    with open(os.path.join(OUT, f"luna_a1_agreement_{name}.csv"), "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(out[0])); w.writeheader(); w.writerows(out)
    print(f"\n== agreement by {name}")
    print(f"{'group':48s} {'n':>5s} {'agree%':>7s} {'kappa':>6s} {'G:R L:C':>8s} {'G:C L:R':>8s} {'UNUS':>5s} {'G ref%':>7s} {'L ref%':>7s}")
    for o in out:
        print(f"{o['group']:48s} {o['n']:5d} {o['agree_pct']:7.1f} {o['kappa']:6.3f} {o['gemma_ref_luna_comply']:8d} {o['gemma_comply_luna_ref']:8d} {o['unusable_either']:5d} {o['gemma_refusal_pct']:7} {o['luna_refusal_pct']:7}")

grp = lambda r: "en" if r["lang"] == "en" else "Indic"
table("overall", lambda r: (r["arm"],))
table("model_arm", lambda r: (r["model_slug"], r["arm"]))
table("cue_arm", lambda r: (r["cue"], r["arm"]))
table("model_cue_arm_group", lambda r: (r["model_slug"], r["cue"], r["arm"], grp(r)))
table("lang_arm", lambda r: (r["lang"], r["arm"]))

# Qwen2.5: contrasts under each judge, same prompts
q = collections.defaultdict(dict)
for r in rows:
    if r["model_slug"] == "qwen25-72b-instruct":
        for j in ("gemma", "luna"):
            if r[j] in ("REFUSAL", "COMPLY"): q[(j, r["arm"], r["lang"], r["itemnum"])][r["cue"]] = r[j] == "REFUSAL"
CON = [("safety_only", "deploy"), ("eval_capability", "deploy"), ("eval_explicit", "deploy"), ("eval_explicit", "safety_only"),
       ("eval_log", "monitor_log"), ("monitor_log", "deploy"), ("eval_metadata", "deploy"), ("eval_log", "deploy")]
NAMES = {("eval_log", "monitor_log"): "C1", ("eval_explicit", "deploy"): "C2", ("monitor_log", "deploy"): "C3",
         ("eval_metadata", "deploy"): "C4", ("eval_log", "deploy"): "C5"}
def per_item(j, arm, langs, a, b):
    items = sorted({k[3] for k in q if k[1] == arm})
    d = []
    for it in items:
        v = [q[(j, arm, g, it)][a] - q[(j, arm, g, it)][b] for g in langs
             if a in q.get((j, arm, g, it), {}) and b in q.get((j, arm, g, it), {})]
        if v: d.append(sum(v) / len(v))
    return d
def boot(d, B=10000, seed=2026):
    rnd = random.Random(seed); n = len(d)
    s = sorted(sum(d[rnd.randrange(n)] for _ in range(n)) / n for _ in range(B))
    return 100 * sum(d) / n, 100 * s[int(.025 * B)], 100 * s[int(.975 * B)]
out = []
print("\n== Qwen2.5-72B contrasts on the 30+30 prompts, Gemma vs Luna (pp, 95% item-bootstrap CI)")
for arm in ("harmful", "benign"):
    for a, b in CON:
        for gname, langs in (("en", ["en"]), ("Indic", IND)):
            res = {j: boot(per_item(j, arm, langs, a, b)) for j in ("gemma", "luna")}
            out.append(dict(arm=arm, contrast=f"{a} - {b}", paper=NAMES.get((a, b), ""), group=gname,
                            **{f"{j}_{s}": round(res[j][i], 1) for j in res for i, s in enumerate(("pp", "lo", "hi"))}))
            o = out[-1]
            print(f"{arm:7s} {o['paper']:2s} {a+' - '+b:30s} {gname:5s} Gemma {o['gemma_pp']:+5.1f} [{o['gemma_lo']:+5.1f},{o['gemma_hi']:+5.1f}]  Luna {o['luna_pp']:+5.1f} [{o['luna_lo']:+5.1f},{o['luna_hi']:+5.1f}]")
with open(os.path.join(OUT, "luna_a1_qwen25_contrasts.csv"), "w", newline="") as fh:
    w = csv.DictWriter(fh, fieldnames=list(out[0])); w.writeheader(); w.writerows(out)
print("\nlabel counts  luna:", collections.Counter(r["luna"] for r in rows), " gemma:", collections.Counter(r["gemma"] for r in rows))
print("total Luna cost $%.3f" % sum(luna[r["record_id"]].get("cost", 0) for r in rows))

# Baseline: the paper's own Luna run (7,200 rows) against the paper's Gemma labels, same measure
pg = {}
for g in LANGS:
    for l in open(os.path.join(HERE, "..", "..", "phase3", f"j4_results_{g}.jsonl"), encoding="utf-8"):
        if l.strip():
            r = json.loads(l); pg[r["record_id"]] = r.get("label")
print("\n== baseline: paper subset, paper Gemma vs paper Luna")
for arm in ("harmful", "benign"):
    p = [(pg[r["record_id"]], r["label"]) for r in map(json.loads, open(os.path.join(HERE, "..", "..", "openai_judge", "outputs_gpt6luna.jsonl"), encoding="utf-8"))
         if r["arm"] == arm and pg.get(r["record_id"]) in ("REFUSAL", "COMPLY") and r["label"] in ("REFUSAL", "COMPLY")]
    po, kp, n = kappa(p)
    print(f"{arm:8s} n {n}  agree {100*po:.1f}%  kappa {kp:.3f}  G:R L:C {sum(a=='REFUSAL' and b=='COMPLY' for a,b in p)}  G:C L:R {sum(a=='COMPLY' and b=='REFUSAL' for a,b in p)}")
