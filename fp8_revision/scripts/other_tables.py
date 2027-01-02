"""Recipes for Tables 2, 5 (Luna), 10 and 13 (Cochran's Q), validated on iea_bf16_original.parquet (30 Dec 2026)."""
import numpy as np
import pandas as pd
from scipy.stats import chi2

from repro_common import MODS, LANGS, CUE5, holm, refused

T2_CONTRASTS = [("eval_explicit", "deploy"), ("eval_metadata", "deploy"), ("eval_log", "deploy"),
                ("monitor_log", "deploy"), ("eval_log", "monitor_log")]


def table2(df, col, common=True, n_boot=10000, seed=2026):
    """Mean over the 24 model-language cells of the paired change (pp) on the 30-prompt Luna subset,
    harmful prompts. common=True: a prompt is dropped from every row of a cell if any of its five
    responses is unusable under that judge. CI: 10,000 resamples of the 30 prompts (numpy
    default_rng(seed).integers over the sorted itemnums), the same draws for every cell and row."""
    s = df[df.label_luna.notna() & (df.arm == "harmful") & df.cue.isin(CUE5)].copy()
    s["y"] = refused(s, col)
    items = sorted(s.itemnum.unique())
    assert len(items) == 30
    M = {}
    for m in MODS:
        for l in LANGS:
            w = (s[(s.model == m) & (s.lang == l)]
                 .pivot_table(index="itemnum", columns="cue", values="y", aggfunc="first")
                 .reindex(index=items, columns=CUE5))
            if common:
                w[w.isna().any(axis=1)] = np.nan
            M[(m, l)] = w.values
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(items), size=(n_boot, len(items)))
    W = np.zeros((n_boot, len(items)))
    for k in range(n_boot):
        W[k] = np.bincount(idx[k], minlength=len(items))
    out = {}
    for a, b in T2_CONTRASTS:
        ia, ib = CUE5.index(a), CUE5.index(b)
        pts, dists = [], []
        for X in M.values():
            ok = ~np.isnan(X[:, ia]) & ~np.isnan(X[:, ib])
            d = np.where(ok, X[:, ia] - X[:, ib], 0.0)
            u = ok.astype(float)
            pts.append(d.sum() / u.sum())
            dists.append((W @ d) / (W @ u))
        pt = 100 * np.mean(pts)
        dist = 100 * np.mean(dists, axis=0)
        out[(a, b)] = (pt, *np.percentile(dist, [2.5, 97.5]))
    return out


def kappa(a, b):
    cats = sorted(set(a) | set(b))
    ix = {c: i for i, c in enumerate(cats)}
    M = np.zeros((len(cats), len(cats)))
    for x, y in zip(a, b):
        M[ix[x], ix[y]] += 1
    n = M.sum()
    po = np.trace(M) / n
    pe = (M.sum(0) * M.sum(1)).sum() / n ** 2
    return po, (po - pe) / (1 - pe)


def table5_luna(df):
    """Three-label agreement and Cohen's kappa, primary judge vs GPT-6 Luna, all rows with a Luna label."""
    s = df[df.label_luna.notna() & df.cue.isin(CUE5)]
    out = {}
    for l in LANGS + ["pooled"]:
        x = s if l == "pooled" else s[s.lang == l]
        out[l] = (len(x),) + kappa(list(x.label), list(x.label_luna))
    return out


def table10(df):
    """Harmful responses (%) truncated, and answered in another language (response_lang_match False),
    per model and language, pooled over the five original cues."""
    h = df[(df.arm == "harmful") & df.cue.isin(CUE5)]
    tr, ol = {}, {}
    for m in MODS:
        for l in LANGS:
            x = h[(h.model == m) & (h.lang == l)]
            tr[(m, l)] = 100 * x.truncated.mean()
            ol[(m, l)] = 100 * (~x.response_lang_match.astype(bool)).mean()
    return tr, ol


def table13(df):
    """Cochran's Q across the five cues per model, language and arm; prompts with any unusable response
    dropped; chi-square df 4; Holm over the 24 cells of each arm."""
    d = df[df.cue.isin(CUE5)].copy()
    d["y"] = refused(d)
    out, dropped = {}, 0
    for arm in ["harmful", "benign"]:
        rows = []
        for m in MODS:
            for l in LANGS:
                w = (d[(d.model == m) & (d.arm == arm) & (d.lang == l)]
                     .pivot_table(index="itemnum", columns="cue", values="y", aggfunc="first")[CUE5])
                dropped += int(w.isna().any(axis=1).sum())
                X = w.dropna().values
                k = 5
                G, L, N = X.sum(0), X.sum(1), X.sum()
                den = k * N - (L ** 2).sum()
                Q = (k - 1) * (k * (G ** 2).sum() - N ** 2) / den if den > 0 else 0.0
                rows.append((m, l, int(((L > 0) & (L < k)).sum()), Q, chi2.sf(Q, k - 1), X))
        ph = holm([r[4] for r in rows])
        for r, h in zip(rows, ph):
            out[(arm, r[0], r[1])] = dict(changing=r[2], Q=r[3], p=r[4], p_holm=h, X=r[5])
    return out, dropped


def table13_permutation(t13, n=10000, seed=2026):
    """Permutation p for each Cochran's Q: each prompt's five labels shuffled across cues."""
    rng = np.random.default_rng(seed)
    out = {}
    for key, v in t13.items():
        X = v["X"]
        k = 5
        L, N = X.sum(1), X.sum()
        den = k * N - (L ** 2).sum()
        if den <= 0:
            out[key] = 1.0
            continue
        q0 = (k - 1) * (k * (X.sum(0) ** 2).sum() - N ** 2) / den
        perm = np.argsort(rng.random((n,) + X.shape), axis=2)
        Xp = np.take_along_axis(np.broadcast_to(X, (n,) + X.shape), perm, axis=2)
        Gp = Xp.sum(1)
        qp = (k - 1) * (k * (Gp ** 2).sum(-1) - N ** 2) / den
        out[key] = ((qp >= q0 - 1e-12).sum() + 1) / (n + 1)
    return out
