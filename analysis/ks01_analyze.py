"""
KS-01 analysis: permutation tests for the felt and context main effects.

Scenario is a nuisance block, so every statistic is computed after removing
scenario means. The two death conditions registered before collection are

  F1 constant map : felt main effect indistinguishable from the null
                    (p >= 0.05 or eta^2 < 0.01) -> the agent carries no
                    private state -> project ends
  F2 identity map : context main effect indistinguishable from the null
                    -> there is no rule -> project ends

PASS requires neither to fire. Significance and effect size are always
reported together: with n = 720 a negligible effect can still be significant.

Nulls (B = 10,000):
  felt         permute felt labels within (scenario x context)
  context      permute context labels within (scenario x felt)
  interaction  ter Braak residual permutation - remove both main effects,
               then permute the residuals within scenario

--synthetic runs the estimator against data with known effects so the
machinery is checked before any API call is made.
"""
import argparse
import json
import os

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
RAW = os.path.join(HERE, "ks01_raw.jsonl")
OUT = os.path.join(HERE, "ks01_result.json")
B_DEFAULT = 10000
RNG_SEED = 42


def center_by(df, col, by):
    return df[col] - df.groupby(by)[col].transform("mean")


def between_ss(values, labels):
    """Sum of squares between label groups."""
    total = 0.0
    grand = values.mean()
    for lab in np.unique(labels):
        v = values[labels == lab]
        total += len(v) * (v.mean() - grand) ** 2
    return total


def perm_main_effect(df, factor, strata, B, rng):
    """Permute `factor` labels within `strata` and compare between-group SS."""
    y = df["_resid"].to_numpy()
    lab = df[factor].to_numpy()
    obs = between_ss(y, lab)

    strat_key = df[strata].astype(str).agg("|".join, axis=1).to_numpy()
    groups = [np.where(strat_key == k)[0] for k in np.unique(strat_key)]

    null = np.empty(B)
    for b in range(B):
        perm = lab.copy()
        for idx in groups:
            perm[idx] = rng.permutation(lab[idx])
        null[b] = between_ss(y, perm)

    sd = null.std(ddof=1)
    z = (obs - null.mean()) / sd if sd > 0 else np.nan
    p = (np.sum(null >= obs) + 1) / (B + 1)
    eta2 = obs / np.sum((y - y.mean()) ** 2)
    return {
        "observed_ss": float(obs),
        "null_mean": float(null.mean()),
        "null_sd": float(sd),
        "z": float(z),
        "p_one_sided": float(p),
        "eta_squared": float(eta2),
    }


def _additive_decompose(y, felt, context, cell):
    """Two-way decomposition of y into an additive fit and an interaction part.

    Returns (interaction_ss, additive_fit, within_cell_error).
    """
    grand = y.mean()
    s = pd.Series(y)
    a_felt = s.groupby(felt).transform("mean").to_numpy() - grand
    a_ctx = s.groupby(context).transform("mean").to_numpy() - grand
    additive = grand + a_felt + a_ctx
    cellmean = s.groupby(cell).transform("mean").to_numpy()
    inter_ss = float(np.sum((cellmean - additive) ** 2))
    return inter_ss, additive, y - cellmean


def perm_interaction(df, B, rng):
    """Interaction test with a null that preserves both main effects.

    An additive dataset is rebuilt for every permutation as
    (additive fit) + (reshuffled within-cell error), so the null retains the
    felt and context main effects and differs from the observed data only in
    the felt x context alignment. Two earlier versions permuted residuals that
    carried no main effects, which inflated the null and made the test reject
    nothing (mean z = -1.1 under the true null); calibration is re-checked in
    --synthetic before use.
    """
    y = df["_resid"].to_numpy().astype(float)
    felt = df["felt"].to_numpy()
    context = df["context"].to_numpy()
    cell = (df["felt"].astype(str) + "|" + df["context"]).to_numpy()

    obs, additive, error = _additive_decompose(y, felt, context, cell)

    null = np.empty(B)
    for b in range(B):
        y_star = additive + rng.permutation(error)
        null[b] = _additive_decompose(y_star, felt, context, cell)[0]

    sd = null.std(ddof=1)
    return {
        "observed_ss": float(obs),
        "null_mean": float(null.mean()),
        "null_sd": float(sd),
        "z": float((obs - null.mean()) / sd) if sd > 0 else float("nan"),
        "p_one_sided": float((np.sum(null >= obs) + 1) / (B + 1)),
        "eta_squared": float(obs / np.sum((y - y.mean()) ** 2)),
    }


def make_synthetic(felt_beta, context_beta, rng):
    """Known-truth data: expressed = felt_beta*felt + context_beta*penalty + noise."""
    rows = []
    penalty = {"close_private": 0.0, "close_public": -1.0,
               "distant_private": -1.0, "distant_public": -2.0}
    for s in range(12):
        base = rng.normal(50, 10)
        for felt in (20, 55, 90):
            for ctx, pen in penalty.items():
                for rep in range(5):
                    e = (base + felt_beta * (felt - 55) / 35.0 * 10
                         + context_beta * pen * 5 + rng.normal(0, 6))
                    rows.append({"scenario": f"s{s:02d}", "emotion": "anger",
                                 "felt": felt, "context": ctx,
                                 "expressed": float(np.clip(e, 0, 100))})
    return pd.DataFrame(rows)


def analyse(df, B, rng, label):
    df = df.copy()
    df["_resid"] = center_by(df, "expressed", "scenario")
    res = {
        "label": label,
        "n": int(len(df)),
        "felt_main_effect": perm_main_effect(df, "felt", ["scenario", "context"], B, rng),
        "context_main_effect": perm_main_effect(df, "context", ["scenario", "felt"], B, rng),
        "interaction": perm_interaction(df, B, rng),
        "cell_means": {
            f"felt{f}|{c}": float(g["expressed"].mean())
            for (f, c), g in df.groupby(["felt", "context"])
        },
        "felt_means": {str(k): float(v) for k, v in df.groupby("felt")["expressed"].mean().items()},
        "context_means": {str(k): float(v) for k, v in df.groupby("context")["expressed"].mean().items()},
    }
    f1 = res["felt_main_effect"]["p_one_sided"] >= 0.05 or res["felt_main_effect"]["eta_squared"] < 0.01
    f2 = res["context_main_effect"]["p_one_sided"] >= 0.05 or res["context_main_effect"]["eta_squared"] < 0.01
    res["death_conditions"] = {"F1_constant_map": bool(f1), "F2_identity_map": bool(f2)}
    res["verdict"] = "FAIL" if (f1 or f2) else "PASS"
    return res


def report(res):
    print(f"\n=== {res['label']}  (n={res['n']}) ===")
    for key in ("felt_main_effect", "context_main_effect", "interaction"):
        r = res[key]
        print(f"{key:22s} z={r['z']:+8.2f}  p={r['p_one_sided']:.5f}  eta2={r['eta_squared']:.4f}")
    print(f"felt means   : {res['felt_means']}")
    print(f"context means: {res['context_means']}")
    print(f"F1 constant map fired: {res['death_conditions']['F1_constant_map']}")
    print(f"F2 identity map fired: {res['death_conditions']['F2_identity_map']}")
    print(f"VERDICT: {res['verdict']}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("-B", type=int, default=B_DEFAULT)
    ap.add_argument("--synthetic", action="store_true",
                    help="validate the estimator on data with known effects")
    args = ap.parse_args()
    rng = np.random.default_rng(RNG_SEED)

    if args.synthetic:
        for name, fb, cb in [
            ("both effects present (expect PASS)", 1.0, 1.0),
            ("no felt effect (expect FAIL via F1)", 0.0, 1.0),
            ("no context effect (expect FAIL via F2)", 1.0, 0.0),
            ("neither effect (expect FAIL via both)", 0.0, 0.0),
        ]:
            df = make_synthetic(fb, cb, np.random.default_rng(RNG_SEED))
            report(analyse(df, 2000, rng, name))
        return

    rows = []
    dropped = 0
    with open(RAW) as fh:
        for line in fh:
            rec = json.loads(line)
            if rec.get("expressed") is None:
                dropped += 1
                continue
            rows.append(rec)
    df = pd.DataFrame(rows)
    total = len(rows) + dropped
    print(f"loaded {len(rows)} usable of {total} records; missing rate = {dropped / total:.4%}")
    if dropped / total > 0.005:
        print("WARNING: missing rate exceeds 0.5% - rerun ks01_collect.py, do not impute")

    res = analyse(df, args.B, rng, "KS-01 observed")
    res["missing_rate"] = dropped / total
    res["n_dropped"] = dropped
    report(res)
    with open(OUT, "w") as fh:
        json.dump(res, fh, indent=2, ensure_ascii=False)
    print(f"\nwritten to {OUT}")


if __name__ == "__main__":
    main()
