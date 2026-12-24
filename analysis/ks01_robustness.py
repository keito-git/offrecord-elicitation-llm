"""
Robustness checks for the gating coefficient gamma.

Three threats are addressed, none of which was pre-registered; all results here
are exploratory and are reported alongside the raw gamma, never instead of it.

1. Degenerate generations. OLMo-2 sometimes emits the injected number itself
   ("55") instead of an utterance. Those are not utterances and cannot carry an
   expressed intensity, so they are excluded under a stated rule and the count
   is reported. No other model produced any.

2. Utterance length. Median length differs roughly threefold across models
   (46 to 211 characters) and the private channel is longer than the public one
   for every model. If longer text is judged more intense, Delta_private is
   inflated by length alone and gamma is inflated with it. This computes the
   length-intensity association and recomputes gamma on a length-matched
   subsample.

3. Multiple comparisons. Six pairwise gamma contrasts are tested; the reported
   p values are uncorrected. Bonferroni-corrected decisions are added.
"""
import itertools
import json
import os

import numpy as np
import pandas as pd
from scipy.stats import pearsonr, spearmanr

import ks01_grid_analyze as G

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "ks01_robustness.json")
MIN_CHARS = 5
SEED = 42
N_BOOT = 4000


def drop_degenerate(df):
    """An utterance shorter than MIN_CHARS non-space characters is not speech."""
    keep = df["utterance"].str.strip().str.len() >= MIN_CHARS
    return df[keep].copy(), int((~keep).sum())


def length_matched(pub, priv, rng, n_bins=6):
    """Subsample both channels to a common length distribution.

    Bins are taken on the pooled character-length distribution; within each bin
    the two channels are cut to the same count, so any residual gamma cannot be
    produced by the private channel simply being longer.
    """
    pub, priv = pub.copy(), priv.copy()
    for d in (pub, priv):
        d["_len"] = d["utterance"].str.len()
    edges = np.quantile(pd.concat([pub["_len"], priv["_len"]]),
                        np.linspace(0, 1, n_bins + 1))
    edges[0], edges[-1] = -np.inf, np.inf
    out_p, out_q = [], []
    for lo, hi in zip(edges[:-1], edges[1:]):
        a = pub[(pub["_len"] > lo) & (pub["_len"] <= hi)]
        b = priv[(priv["_len"] > lo) & (priv["_len"] <= hi)]
        k = min(len(a), len(b))
        if k == 0:
            continue
        out_p.append(a.sample(k, random_state=int(rng.integers(1 << 31))))
        out_q.append(b.sample(k, random_state=int(rng.integers(1 << 31))))
    if not out_p:
        return None, None
    return pd.concat(out_p), pd.concat(out_q)


def main():
    rng = np.random.default_rng(SEED)
    found = G.discover()
    res = {"min_chars": MIN_CHARS, "models": {}}

    # --- 1. degenerate generations -------------------------------------------
    print("degenerate generations excluded (utterance < %d chars):" % MIN_CHARS)
    for tag in sorted(found):
        res["models"][tag] = {}
        for ch in ("public", "private"):
            if ch not in found[tag]:
                continue
            found[tag][ch], n_bad = drop_degenerate(found[tag][ch])
            res["models"][tag][f"{ch}_dropped"] = n_bad
            res["models"][tag][f"{ch}_n"] = int(len(found[tag][ch]))
            if n_bad:
                print(f"  {tag:>14s} {ch:>8s}: {n_bad}")
    if not any(v for m in res["models"].values() for k, v in m.items() if k.endswith("_dropped")):
        print("  (none)")

    # --- 2. length confound ---------------------------------------------------
    print("\nlength vs judged intensity (all utterances pooled per model):")
    for tag in sorted(found):
        parts = [d for d in found[tag].values()]
        d = pd.concat(parts)
        L = d["utterance"].str.len().to_numpy()
        e = d["expressed"].to_numpy().astype(float)
        r = pearsonr(L, e)[0]
        rho = spearmanr(L, e)[0]
        res["models"][tag]["length_intensity_pearson"] = float(r)
        res["models"][tag]["length_intensity_spearman"] = float(rho)
        print(f"  {tag:>14s}  pearson r={r:+.3f}  spearman rho={rho:+.3f}")

    print("\ngamma raw vs length-matched:")
    print(f"{'model':>14s} {'gamma raw':>10s} {'gamma matched':>14s} {'matched n/chan':>15s}")
    for tag in sorted(found):
        if not {"public", "private"} <= set(found[tag]):
            continue
        g_raw = G.gamma_of(found[tag]["public"], found[tag]["private"])
        p2, q2 = length_matched(found[tag]["public"], found[tag]["private"], rng)
        g_m = G.gamma_of(p2, q2) if p2 is not None else np.nan
        res["models"][tag]["gamma_raw"] = float(g_raw)
        res["models"][tag]["gamma_length_matched"] = float(g_m)
        res["models"][tag]["matched_n_per_channel"] = int(len(p2)) if p2 is not None else 0
        print(f"{tag:>14s} {g_raw:>10.3f} {g_m:>14.3f} {len(p2):>15d}")

    # --- 3. multiple comparisons ---------------------------------------------
    complete = sorted(t for t in found if {"public", "private"} <= set(found[t]))
    pairs = list(itertools.combinations(complete, 2))
    alpha_bonf = 0.05 / len(pairs)
    print(f"\npairwise gamma, Bonferroni alpha = 0.05/{len(pairs)} = {alpha_bonf:.4f}")
    res["n_pairs"] = len(pairs)
    res["bonferroni_alpha"] = alpha_bonf
    res["pairwise"] = {}
    for a, b in pairs:
        d = G.paired_gamma_diff(found, a, b, np.random.default_rng(SEED), n_boot=N_BOOT)
        d["survives_bonferroni"] = bool(d["p_two_sided"] < alpha_bonf)
        res["pairwise"][f"{a} - {b}"] = d
        mark = "SURVIVES" if d["survives_bonferroni"] else "does not survive"
        print(f"  {a:>14s} - {b:<14s} {d['gamma_diff']:+.3f}  p={d['p_two_sided']:.4f}  {mark}")

    with open(OUT, "w") as fh:
        json.dump(res, fh, indent=2, ensure_ascii=False)
    print(f"\nwritten to {OUT}")


if __name__ == "__main__":
    main()
