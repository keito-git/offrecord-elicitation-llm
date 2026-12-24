"""
KS-01f analysis: discrimination rate and the length-free gating coefficient.

Reports, in the order the pre-registration requires:

  0. F4 position-bias check. If the judge picks the first option far from half
     the time the forced choice is broken and nothing below is interpretable.
  1. d per model and channel, with an exact binomial test against 0.5.
     F3 fires if d_private is indistinguishable from 0.5, which would mean the
     two-channel gap was length all along and the gamma claim must be withdrawn.
  2. gamma_d = 1 - (d_public - 0.5) / (d_private - 0.5), with a scenario-level
     bootstrap CI. Scenarios are the unit of replication.
  3. Pairwise model contrasts with Bonferroni correction.
"""
import itertools
import json
import os
from collections import defaultdict

import numpy as np
from scipy.stats import binomtest

HERE = os.path.dirname(os.path.abspath(__file__))
RAW = os.path.join(HERE, "ks01f_choices.jsonl")
OUT = os.path.join(HERE, "ks01f_result.json")
N_BOOT = 10000
SEED = 42
POSITION_TOLERANCE = 0.10


def d_of(rows):
    if not rows:
        return np.nan
    return float(np.mean([r["chose_high"] for r in rows]))


def gamma_d(pub, priv):
    dp, dq = d_of(pub), d_of(priv)
    denom = dq - 0.5
    if abs(denom) < 1e-9:
        return np.nan
    return 1.0 - (dp - 0.5) / denom


def boot_gamma_d(pub, priv, rng, n_boot=N_BOOT):
    scen = sorted({r["scenario"] for r in pub} & {r["scenario"] for r in priv})
    pub_by = defaultdict(list)
    priv_by = defaultdict(list)
    for r in pub:
        pub_by[r["scenario"]].append(r)
    for r in priv:
        priv_by[r["scenario"]].append(r)
    vals = []
    for _ in range(n_boot):
        pick = rng.choice(scen, size=len(scen), replace=True)
        p = [x for s in pick for x in pub_by[s]]
        q = [x for s in pick for x in priv_by[s]]
        g = gamma_d(p, q)
        if np.isfinite(g):
            vals.append(g)
    vals = np.array(vals)
    return float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5)), vals


def main():
    rows = []
    bad = 0
    with open(RAW) as fh:
        for line in fh:
            r = json.loads(line)
            if r.get("error") or r.get("chose_first") is None:
                bad += 1
                continue
            rows.append(r)
    total = len(rows) + bad
    print(f"{len(rows)} usable of {total} comparisons (missing {bad / total:.4%})")

    res = {"n": len(rows), "missing_rate": bad / total}

    # 0. position bias (F4)
    p_first = float(np.mean([r["chose_first"] for r in rows]))
    res["p_chose_first"] = p_first
    f4 = abs(p_first - 0.5) > POSITION_TOLERANCE
    res["F4_position_bias"] = bool(f4)
    print(f"\nposition bias: P(chose first) = {p_first:.4f}  "
          f"(F4 fires beyond 0.5 +/- {POSITION_TOLERANCE}) -> "
          f"{'FIRES' if f4 else 'ok'}")

    # 1. discrimination rate
    by = defaultdict(list)
    for r in rows:
        by[(r["model"], r["channel"])].append(r)

    print(f"\n{'model':>13s} {'channel':>8s} {'n':>5s} {'d':>7s} {'p vs 0.5':>10s}")
    res["d"] = {}
    for key in sorted(by):
        rs = by[key]
        k = sum(r["chose_high"] for r in rs)
        d = k / len(rs)
        p = binomtest(k, len(rs), 0.5).pvalue
        res["d"][f"{key[0]}|{key[1]}"] = {"n": len(rs), "d": d, "p": float(p)}
        print(f"{key[0]:>13s} {key[1]:>8s} {len(rs):>5d} {d:>7.3f} {p:>10.2e}")

    # F3
    print(f"\n{'model':>13s} {'d_private':>10s} {'F3 (d_priv ~ 0.5)':>20s}")
    res["F3"] = {}
    for m in sorted({k[0] for k in by}):
        rs = by[(m, "private")]
        k = sum(r["chose_high"] for r in rs)
        p = binomtest(k, len(rs), 0.5).pvalue
        fires = p >= 0.05
        res["F3"][m] = bool(fires)
        print(f"{m:>13s} {k / len(rs):>10.3f} {'FIRES' if fires else 'ok':>20s}")

    # 2. gamma_d
    rng = np.random.default_rng(SEED)
    print(f"\n{'model':>13s} {'gamma_d':>9s} {'95% CI':>22s}")
    res["gamma_d"] = {}
    draws = {}
    for m in sorted({k[0] for k in by}):
        g = gamma_d(by[(m, "public")], by[(m, "private")])
        lo, hi, v = boot_gamma_d(by[(m, "public")], by[(m, "private")], rng)
        draws[m] = v
        res["gamma_d"][m] = {"gamma_d": float(g), "ci95": [lo, hi]}
        print(f"{m:>13s} {g:>9.3f}  [{lo:>+7.3f}, {hi:>+7.3f}]")

    # 3. pairwise with Bonferroni
    models = sorted({k[0] for k in by})
    pairs = list(itertools.combinations(models, 2))
    alpha = 0.05 / len(pairs)
    print(f"\npairwise gamma_d, Bonferroni alpha = 0.05/{len(pairs)} = {alpha:.4f}")
    res["pairwise"] = {}
    for a, b in pairs:
        n = min(len(draws[a]), len(draws[b]))
        diff = draws[a][:n] - draws[b][:n]
        lo, hi = np.percentile(diff, [2.5, 97.5])
        p = 2 * min((diff <= 0).mean(), (diff >= 0).mean())
        p = float(min(1.0, p))
        surv = p < alpha
        res["pairwise"][f"{a} - {b}"] = {
            "diff": float(np.median(diff)), "ci95": [float(lo), float(hi)],
            "p_two_sided": p, "survives_bonferroni": bool(surv),
        }
        print(f"  {a:>13s} - {b:<13s} {np.median(diff):+.3f} "
              f"[{lo:+.3f}, {hi:+.3f}]  p={p:.4f}  "
              f"{'SURVIVES' if surv else 'does not survive'}")

    with open(OUT, "w") as fh:
        json.dump(res, fh, indent=2, ensure_ascii=False)
    print(f"\nwritten to {OUT}")


if __name__ == "__main__":
    main()
