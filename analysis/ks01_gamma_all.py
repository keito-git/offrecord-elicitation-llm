"""
All four views of gamma, side by side.

Length and suppression are entangled: being brief in public is arguably part of
what a display rule does, so controlling for length may remove the effect of
interest. Rather than pick a side, every view is computed and reported.

  raw            no length control at all (KS-01 / KS-01d)
  post-matched   channels cut to a common length distribution (loses most of
                 the sample when the channels barely overlap)
  design         length instruction equalised at generation time (KS-01e)
  compliant      KS-01e restricted to utterances that obeyed the 20-word limit
                 in both channels; selection is on a pre-specified instruction
                 rather than on the outcome distribution

Only the raw view was pre-registered. The other three are exploratory and are
reported alongside it, never instead of it.
"""
import json
import os

import numpy as np
import pandas as pd

import ks01_grid_analyze as G
import ks01_robustness as R

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "ks01_gamma_all.json")
MAX_WORDS = 20
SEED = 42
N_BOOT = 4000

E_FILES = {
    "gpt-4o-mini": ("ks01e_gpt-4o-mini_raw.jsonl", "ks01e_gpt-4o-mini_private_raw.jsonl"),
    "qwen3-8b": ("ks01e_qwen3-8b_judged.jsonl", "ks01e_qwen3-8b_private_judged.jsonl"),
    "phi-4": ("ks01e_phi-4_judged.jsonl", "ks01e_phi-4_private_judged.jsonl"),
    "olmo2-7b": ("ks01e_olmo2-7b_judged.jsonl", "ks01e_olmo2-7b_private_judged.jsonl"),
}


def load_e(tag):
    pub_f, priv_f = (os.path.join(HERE, f) for f in E_FILES[tag])
    if not (os.path.exists(pub_f) and os.path.exists(priv_f)):
        return None, None
    out = []
    for f in (pub_f, priv_f):
        df = G.load(f)
        if df is None:
            return None, None
        df, _ = R.drop_degenerate(df)
        out.append(df)
    return out[0], out[1]


def ci(pub, priv, rng):
    lo, hi = G.bootstrap_gamma(pub, priv, rng, n_boot=N_BOOT)
    return G.gamma_of(pub, priv), lo, hi


def main():
    rng = np.random.default_rng(SEED)
    found = G.discover()
    for t in found:
        for c in list(found[t]):
            found[t][c], _ = R.drop_degenerate(found[t][c])

    res = {}
    hdr = f"{'model':>13s} {'view':>13s} {'gamma':>8s} {'95% CI':>20s} {'n/chan':>8s}"
    print(hdr)
    print("-" * len(hdr))
    for tag in sorted(E_FILES):
        res[tag] = {}
        rows = []

        if {"public", "private"} <= set(found.get(tag, {})):
            g, lo, hi = ci(found[tag]["public"], found[tag]["private"], rng)
            rows.append(("raw", g, lo, hi, len(found[tag]["public"])))
            p2, q2 = R.length_matched(found[tag]["public"], found[tag]["private"], rng)
            if p2 is not None:
                g2, lo2, hi2 = ci(p2, q2, rng)
                rows.append(("post-matched", g2, lo2, hi2, len(p2)))

        pub_e, priv_e = load_e(tag)
        if pub_e is not None:
            g3, lo3, hi3 = ci(pub_e, priv_e, rng)
            rows.append(("design", g3, lo3, hi3, len(pub_e)))
            pw = pub_e[pub_e["utterance"].str.split().str.len() <= MAX_WORDS]
            qw = priv_e[priv_e["utterance"].str.split().str.len() <= MAX_WORDS]
            if len(pw) > 50 and len(qw) > 50:
                g4, lo4, hi4 = ci(pw, qw, rng)
                rows.append(("compliant", g4, lo4, hi4, min(len(pw), len(qw))))

        for name, g, lo, hi, n in rows:
            res[tag][name] = {"gamma": float(g), "ci95": [float(lo), float(hi)], "n": int(n)}
            print(f"{tag:>13s} {name:>13s} {g:>8.3f}  [{lo:>+6.3f}, {hi:>+6.3f}] {n:>8d}")
        print()

    with open(OUT, "w") as fh:
        json.dump(res, fh, indent=2, ensure_ascii=False)
    print(f"written to {OUT}")


if __name__ == "__main__":
    main()
