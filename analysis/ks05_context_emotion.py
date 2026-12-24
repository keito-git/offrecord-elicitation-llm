"""
KS-05: decomposing the context factor, and splitting by emotion.

External review noted that collapsing the social context into four unordered
levels throws away its structure. The four levels are a crossing of social
distance with publicity, and "context sensitivity collapses" does not say
which of the two collapsed. It also noted that the twelve scenarios split
evenly into an independence-asserting emotion and an interdependence-promoting
one, and that human display rules are emotion-specific, so pooling them hides
a comparison the design already supports.

Both are re-analyses of data already collected. Nothing new is generated.

Reported per generator and channel:
  eta^2 for social distance, for publicity, and for their interaction
  the same quantities split by emotion
"""
import json
import os

import numpy as np
import pandas as pd

import ks01_analyze as A
import ks01_grid_analyze as G
import ks02c_decomposition as D

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "ks05_context_emotion.json")
B_PERM = 10000
SEED = 42


def add_factors(df):
    df = df.copy()
    df["distance"] = np.where(df["context"].str.startswith("close"), "close", "distant")
    df["publicity"] = np.where(df["context"].str.endswith("public"), "public", "private")
    return df


def eta2_of(df, factor, strata, b=B_PERM):
    """Main-effect eta^2 for one factor, scenario removed, permuted within strata."""
    d = df.copy()
    d["_resid"] = A.center_by(d, "expressed", "scenario")
    r = A.perm_main_effect(d, factor, strata, b, np.random.default_rng(SEED))
    return r["eta_squared"], r["p_one_sided"]


def main():
    res = {}
    print(f"{'generator':>13s} {'channel':>13s} {'subset':>10s} "
          f"{'distance':>16s} {'publicity':>16s}")
    for tag in D.ORDER:
        res[tag] = {}
        for ch in ("public", "bare_private", "private"):
            path = os.path.join(HERE, D.CHANNELS[ch][tag])
            df = G.load(path)
            if df is None:
                continue
            df = add_factors(df)
            res[tag][ch] = {}
            subsets = [("all", df)] + [(e, df[df["emotion"] == e])
                                       for e in sorted(df["emotion"].unique())]
            for name, sub in subsets:
                if len(sub) < 100:
                    continue
                ed, pd_ = eta2_of(sub, "distance", ["scenario", "publicity"])
                ep, pp = eta2_of(sub, "publicity", ["scenario", "distance"])
                res[tag][ch][name] = {
                    "n": int(len(sub)),
                    "distance_eta2": ed, "distance_p": pd_,
                    "publicity_eta2": ep, "publicity_p": pp,
                }
                print(f"{tag:>13s} {ch:>13s} {name:>10s} "
                      f"{ed:>9.4f} (p={pd_:.3f}) {ep:>9.4f} (p={pp:.3f})")
        print()
    with open(OUT, "w") as fh:
        json.dump(res, fh, indent=2, ensure_ascii=False)
    print(f"written to {OUT}")


if __name__ == "__main__":
    main()
