"""RJ-01 analysis: correlation of each judge with human emotion intensity.

Pearson and Spearman correlations per emotion and judge, with 95% bootstrap
intervals over tweets (2,000 draws, fixed seed). For reference, the human
annotations have split-half reliability between 0.82 and 0.92
(Mohammad & Kiritchenko, 2018), which bounds what any reader can reach.
"""
import json
import os

import numpy as np
from scipy.stats import pearsonr, spearmanr

import rj01_human_validation as V

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "rj01_result.json")
B = 2000


def boot_r(x, y, fn, rng):
    n = len(x)
    vals = []
    for _ in range(B):
        i = rng.integers(0, n, n)
        vals.append(fn(x[i], y[i])[0])
    return [float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))]


def main():
    items = {(it["emotion"], it["id"]): it for it in V.load_items()}
    scores = {}
    for line in open(V.OUT):
        r = json.loads(line)
        if r.get("score") is not None:
            scores[(r["judge"], r["emotion"], r["id"])] = r["score"]
    rng = np.random.default_rng(20261222)
    res = {}
    for jk in V.JUDGES:
        res[jk] = {}
        for e in V.EMOS + ("all",):
            keys = [k for k in items if (e == "all" or k[0] == e)]
            have = [k for k in keys if (jk,) + k in scores]
            h = np.array([items[k]["human"] for k in have])
            s = np.array([scores[(jk,) + k] for k in have], float)
            res[jk][e] = {"n": len(have), "n_missing": len(keys) - len(have),
                          "pearson": float(pearsonr(h, s)[0]),
                          "pearson_ci": boot_r(h, s, pearsonr, rng),
                          "spearman": float(spearmanr(h, s)[0])}
    # agreement between judges on the same tweets
    pairs = {}
    for a, b in (("j1", "j2"), ("j1", "j3"), ("j2", "j3")):
        common = [k for k in items if (a,) + k in scores and (b,) + k in scores]
        pairs[f"{a}-{b}"] = float(pearsonr([scores[(a,) + k] for k in common],
                                           [scores[(b,) + k] for k in common])[0])
    # mean of the three judges
    common = [k for k in items if all((j,) + k in scores for j in V.JUDGES)]
    mean_s = np.array([np.mean([scores[(j,) + k] for j in V.JUDGES]) for k in common])
    h = np.array([items[k]["human"] for k in common])
    res["judge_agreement_pearson"] = pairs
    res["mean_of_judges_all"] = {"n": len(common), "pearson": float(pearsonr(h, mean_s)[0])}
    res["human_split_half_reliability"] = "0.82-0.92 (Mohammad & Kiritchenko, 2018)"
    json.dump(res, open(OUT, "w"), indent=2)
    for jk in V.JUDGES:
        print(jk, {e: round(res[jk][e]["pearson"], 3) for e in V.EMOS + ("all",)},
              "missing", res[jk]["all"]["n_missing"])
    print(pairs, res["mean_of_judges_all"])


if __name__ == "__main__":
    main()
