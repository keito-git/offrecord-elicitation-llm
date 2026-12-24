"""
KS-02e: a correct test for the collapse of context sensitivity.

An earlier draft argued that the collapse was established because the marginal
confidence intervals of the public and the bare private channel did not
overlap. That claim was false: the intervals overlap for all four generators,
as the table in the same draft showed. Non-overlap implies significance but
significance does not imply non-overlap, so comparing marginal intervals was
the wrong instrument regardless.

The quantity of interest is the ratio

    R = eta^2_c(public) / eta^2_c(bare private),

and it is tested directly. The twelve scenarios are the unit of replication and
are shared by both channels, so each bootstrap draw resamples scenarios once
and recomputes both channels on that same draw. Resampling the channels
independently would add variance unrelated to the contrast.

Two levels are reported. Per generator, R with a bootstrap interval and a
one-sided p for R <= 1. Across generators, a stratified test that permutes the
channel label within scenario and generator, which asks whether the collapse
holds at the population level rather than in any one model.
"""
import json
import os

import numpy as np
import pandas as pd

import ks01_analyze as A
import ks01_grid_analyze as G
import ks02c_decomposition as D

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "ks02e_collapse.json")
N_BOOT = 3000
B_PERM = 10000
SEED = 42


def ctx_eta2(df, b=None):
    """Context main-effect eta^2, computed directly.

    An earlier version obtained this by calling the full analyser, which runs
    an inner permutation test whose p-value is never used here. That made each
    outer draw hundreds of times more expensive than it needed to be, and the
    outer count was then cut to keep the runtime tolerable, which silently put
    the reported p at the resolution floor. Only the point estimate is needed,
    so it is computed in closed form.
    """
    y = df["expressed"].to_numpy().astype(float)
    scen = df["scenario"].to_numpy()
    s = pd.Series(y)
    resid = y - s.groupby(scen).transform("mean").to_numpy()
    ctx = df["context"].to_numpy()
    grand = resid.mean()
    between = 0.0
    for lab in np.unique(ctx):
        v = resid[ctx == lab]
        between += len(v) * (v.mean() - grand) ** 2
    total = float(np.sum((resid - grand) ** 2))
    return between / total if total > 0 else 0.0


def paired_ratio(pub, bare, rng, n_boot=N_BOOT):
    scen = sorted(set(pub["scenario"]) & set(bare["scenario"]))
    pg = {s: pub[pub["scenario"] == s] for s in scen}
    bg = {s: bare[bare["scenario"] == s] for s in scen}
    obs = ctx_eta2(pub) / ctx_eta2(bare)
    ratios, diffs = [], []
    for _ in range(n_boot):
        pick = rng.choice(scen, size=len(scen), replace=True)
        p = pd.concat([pg[s] for s in pick])
        b = pd.concat([bg[s] for s in pick])
        ep, eb = ctx_eta2(p), ctx_eta2(b)
        if eb > 0:
            ratios.append(ep / eb)
            diffs.append(ep - eb)
    ratios, diffs = np.array(ratios), np.array(diffs)
    return {
        "ratio": float(obs),
        "ratio_ci95": [float(np.percentile(ratios, 2.5)), float(np.percentile(ratios, 97.5))],
        "diff_ci95": [float(np.percentile(diffs, 2.5)), float(np.percentile(diffs, 97.5))],
        "p_ratio_le_1": float(np.mean(ratios <= 1.0)),
    }


def stratified_across_generators(data, rng, B=B_PERM):
    """Permute the channel label within scenario and generator.

    Asks whether context sensitivity is higher in public than in bare private
    at the population level, pooling evidence over generators instead of
    requiring any single model to reach significance on twelve scenarios.
    """
    frames = []
    for tag, (pub, bare) in data.items():
        p = pub.copy(); p["_ch"] = "pub"; p["_gen"] = tag
        b = bare.copy(); b["_ch"] = "bare"; b["_gen"] = tag
        frames += [p, b]
    all_df = pd.concat(frames, ignore_index=True)

    def stat(df):
        vals = []
        for tag in data:
            sub = df[df["_gen"] == tag]
            a = ctx_eta2(sub[sub["_ch"] == "pub"])
            c = ctx_eta2(sub[sub["_ch"] == "bare"])
            vals.append(a - c)
        return float(np.mean(vals))

    obs = stat(all_df)
    null = np.empty(B)
    for i in range(len(null)):
        d = all_df.copy()
        lab = d["_ch"].to_numpy().copy()
        for (_g, _s), idx in d.groupby(["_gen", "scenario"]).groups.items():
            ii = np.asarray(idx)
            lab[ii] = rng.permutation(lab[ii])
        d["_ch"] = lab
        null[i] = stat(d)
    sd = null.std(ddof=1)
    return {
        "mean_diff": obs,
        "null_mean": float(null.mean()),
        "z": float((obs - null.mean()) / sd) if sd > 0 else float("nan"),
        "p_one_sided": float((np.sum(null >= obs) + 1) / (len(null) + 1)),
        "n_perm": int(len(null)),
    }


def main():
    rng = np.random.default_rng(SEED)
    data, res = {}, {}
    print(f"{'generator':>13s} {'R':>6s} {'ratio 95% CI':>22s} {'p(R<=1)':>9s}")
    for tag in D.ORDER:
        pub = G.load(os.path.join(HERE, D.CHANNELS["public"][tag]))
        bare = G.load(os.path.join(HERE, D.CHANNELS["bare_private"][tag]))
        if pub is None or bare is None:
            continue
        data[tag] = (pub, bare)
        r = paired_ratio(pub, bare, rng)
        res[tag] = r
        print(f"{tag:>13s} {r['ratio']:>6.2f} "
              f"[{r['ratio_ci95'][0]:>8.2f}, {r['ratio_ci95'][1]:>8.2f}] "
              f"{r['p_ratio_le_1']:>9.4f}")

    print("\nstratified test across generators (channel label permuted within scenario and generator)")
    s = stratified_across_generators(data, np.random.default_rng(SEED))
    res["_stratified"] = s
    print(f"  mean eta^2_c difference = {s['mean_diff']:+.4f}   z = {s['z']:+.2f}   "
          f"p = {s['p_one_sided']:.5f}   ({s['n_perm']} permutations)")

    with open(OUT, "w") as fh:
        json.dump(res, fh, indent=2, ensure_ascii=False)
    print(f"\nwritten to {OUT}")


if __name__ == "__main__":
    main()
