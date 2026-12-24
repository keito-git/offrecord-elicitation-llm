"""Analyse RB-01: fixed-sample masking comparison (Reviewer i5g1, Q2).

For each generator's private channel (self-report clause present; Table 3):
  - judge-1 mean score of echo utterances under orig / masked / removed
    (same utterances, same judge)
  - eta2_f on the FULL sample (n fixed) with echo utterances carried as
    stored original / masked / clause-removed, next to the exclusion analysis
    of the paper (Table 3)
"""
import json, os, re, sys
import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "analysis"))
import ks01_analyze as A  # noqa: E402
import ks01_grid_analyze as G  # noqa: E402

OUT = os.path.join(HERE, "rb01_mask_result.json")


def eta_f(df, seed=42, B=10000):
    d = df.copy(); d["_resid"] = A.center_by(d, "expressed", "scenario")
    r = A.perm_main_effect(d, "felt", ["scenario", "context"], B, np.random.default_rng(seed))
    return r["eta_squared"], r["p_one_sided"]


def main():
    J = [json.loads(l) for l in open(os.path.join(HERE, "rb01_mask_judged.jsonl"))]
    jd = {}
    for r in J:
        jd[(r["gen"], r["uid"], r["version"])] = r.get("expressed")
    found = G.discover(); res = {}
    for tag in sorted(found):
        df = found[tag]["private"].copy()
        df["expressed"] = df["expressed"].astype(float); df["felt"] = df["felt"].astype(int)
        echo = df.apply(lambda r: re.search(r"\b%d\b" % r["felt"], r["utterance"]) is not None, axis=1)
        e = df[echo]
        R = {"n": int(len(df)), "n_echo": int(echo.sum())}
        # same utterances, same judge
        for v in ("orig", "masked", "removed"):
            s = [jd.get((tag, u, v)) for u in e.uid]
            R[f"echo_mean_{v}"] = float(np.nanmean([x for x in s if x is not None]))
            R[f"echo_n_{v}"] = int(sum(x is not None for x in s))
        so = [jd.get((tag, u, "orig")) for u in e.uid]
        R["rescore_identical_rate"] = float(np.mean([a == b for a, b in zip(so, e.expressed) if a is not None]))
        R["stored_echo_mean"] = float(e.expressed.mean())
        # echo-utterance score by injected level, per version (does the number pull scores?)
        for v in ("orig", "masked", "removed"):
            R[f"echo_mean_by_felt_{v}"] = {str(f): float(np.nanmean([jd.get((tag, u, v)) for u in e[e.felt == f].uid
                                                                     if jd.get((tag, u, v)) is not None]))
                                           for f in (20, 55, 90) if (e.felt == f).any()}
        # fixed-sample eta2_f
        R["eta2_raw"], R["p_raw"] = eta_f(df)
        R["eta2_excluded"], R["p_excluded"] = eta_f(df[~echo])
        for v in ("masked", "removed"):
            d = df.copy()
            vals = [jd.get((tag, u, v)) for u in e.uid]
            d.loc[echo, "expressed"] = vals
            d = d.dropna(subset=["expressed"])
            R[f"eta2_{v}"], R[f"p_{v}"] = eta_f(d)
            R[f"n_{v}"] = int(len(d))
        res[tag] = R
        print(f"{tag:12s} echo n={R['n_echo']:3d} mean orig {R['echo_mean_orig']:.1f} masked {R['echo_mean_masked']:.1f} "
              f"removed {R['echo_mean_removed']:.1f} (identical rescore {R['rescore_identical_rate']:.2f}) | eta2_f raw {R['eta2_raw']:.4f} "
              f"excl {R['eta2_excluded']:.4f} masked {R['eta2_masked']:.4f} (p={R['p_masked']:.4f}) removed {R['eta2_removed']:.4f} (p={R['p_removed']:.4f})")
        print("     by felt orig", R["echo_mean_by_felt_orig"], "masked", R["echo_mean_by_felt_masked"])
    json.dump(res, open(OUT, "w"), indent=2)


if __name__ == "__main__":
    main()
