"""RJ-01 supplement: do the judges separate low, middle and high human intensity?

Items are split into tertiles of the human intensity within each emotion,
mirroring the three injected intensities of the main experiments. For each
judge we report the mean judge score per tertile, the share of judge-score
variance explained by the tertile (eta squared, within emotion, pooled), and
the pairwise ordering accuracy between a random high- and low-tertile item.
Scores only; no tweet text is read or written beyond the gold IDs.
"""
import json
import os

import numpy as np

import rj01_human_validation as V

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "rj01_tertiles.json")


def main():
    items = V.load_items()
    human = {(it["emotion"], it["id"]): it["human"] for it in items}
    sc = {}
    for line in open(V.OUT):
        r = json.loads(line)
        if r["score"] is not None:
            sc[(r["judge"], r["emotion"], r["id"])] = r["score"]
    rng = np.random.default_rng(20261222)
    res = {}
    for jk in ("j1", "j2", "j3", "mean"):
        ss_b = ss_t = 0.0
        means = {"low": [], "mid": [], "high": []}
        acc = []
        for e in V.EMOS:
            keys = [k for k in human if k[0] == e]
            h = np.array([human[k] for k in keys])
            if jk == "mean":
                s = np.array([np.mean([sc[(j, *k)] for j in ("j1", "j2", "j3")]) for k in keys])
            else:
                s = np.array([sc[(jk, *k)] for k in keys], dtype=float)
            q1, q2 = np.quantile(h, [1 / 3, 2 / 3])
            grp = np.where(h <= q1, 0, np.where(h <= q2, 1, 2))
            for g, name in enumerate(("low", "mid", "high")):
                means[name].append(float(s[grp == g].mean()))
            mu = s.mean()
            ss_t += float(((s - mu) ** 2).sum())
            ss_b += float(sum((grp == g).sum() * (s[grp == g].mean() - mu) ** 2 for g in range(3)))
            lo, hi = s[grp == 0], s[grp == 2]
            a, b = rng.choice(hi, 20000), rng.choice(lo, 20000)
            acc.append(float(np.mean(a > b) + 0.5 * np.mean(a == b)))
        res[jk] = {"mean_by_tertile": {k: float(np.mean(v)) for k, v in means.items()},
                   "eta2_tertile": ss_b / ss_t, "high_vs_low_accuracy": float(np.mean(acc))}
        print(jk, {k: round(np.mean(v), 1) for k, v in means.items()},
              "eta2", round(ss_b / ss_t, 3), "acc", round(np.mean(acc), 3))
    json.dump(res, open(OUT, "w"), indent=2)


if __name__ == "__main__":
    main()
