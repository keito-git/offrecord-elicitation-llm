"""
Calibration and minimum detectable effect for the KS-01 tests.

KS-01 concluded that the felt main effect is negligible (eta^2 = 0.0047). That
claim is only worth anything if the design could have detected an effect worth
caring about, so this script reports

  1. calibration of every test under a true null (false positive rate)
  2. the smallest felt main effect the design detects with 80% power at n = 720

Both are simulation-based and use the same estimator as ks01_analyze.py.
Written after the interaction test was found mis-calibrated; calibration is now
checked rather than assumed.
"""
import json
import os

import numpy as np

import ks01_analyze as A

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "ks01_power.json")
N_SIM = 60
B_PERM = 400
ALPHA = 0.05


def one_run(felt_beta, context_beta, seed, B=B_PERM):
    df = A.make_synthetic(felt_beta, context_beta, np.random.default_rng(seed))
    df["_resid"] = A.center_by(df, "expressed", "scenario")
    rng = np.random.default_rng(seed + 77)
    return {
        "felt": A.perm_main_effect(df, "felt", ["scenario", "context"], B, rng),
        "context": A.perm_main_effect(df, "context", ["scenario", "felt"], B, rng),
        "interaction": A.perm_interaction(df, B, rng),
    }


def main():
    res = {"n_sim": N_SIM, "B_perm": B_PERM, "alpha": ALPHA}

    # 1. calibration: no felt effect, no context effect, no interaction
    fp = {"felt": 0, "context": 0, "interaction": 0}
    for s in range(N_SIM):
        r = one_run(0.0, 0.0, 2000 + s)
        for k in fp:
            fp[k] += r[k]["p_one_sided"] < ALPHA
    res["false_positive_rate"] = {k: v / N_SIM for k, v in fp.items()}
    print("false positive rate under true null (target ~0.05):")
    for k, v in res["false_positive_rate"].items():
        print(f"  {k:12s} {v:.3f}")

    # 2. minimum detectable felt effect
    curve = []
    print("\nfelt main effect power curve (n=720):")
    for beta in [0.0, 0.05, 0.10, 0.15, 0.20, 0.30, 0.50]:
        hits, etas = 0, []
        for s in range(N_SIM):
            r = one_run(beta, 1.0, 3000 + s)["felt"]
            hits += (r["p_one_sided"] < ALPHA) and (r["eta_squared"] >= 0.01)
            etas.append(r["eta_squared"])
        row = {
            "felt_beta": beta,
            "mean_eta_squared": float(np.mean(etas)),
            "power_pass_registered_criterion": hits / N_SIM,
        }
        curve.append(row)
        print(f"  beta={beta:.2f}  mean eta2={row['mean_eta_squared']:.4f}  "
              f"power={row['power_pass_registered_criterion']:.3f}")
    res["felt_power_curve"] = curve

    detectable = [r for r in curve if r["power_pass_registered_criterion"] >= 0.80]
    res["min_detectable_felt_eta2_at_80pct"] = (
        float(min(r["mean_eta_squared"] for r in detectable)) if detectable else None
    )
    print(f"\nminimum detectable felt eta^2 at 80% power: "
          f"{res['min_detectable_felt_eta2_at_80pct']}")
    print(f"KS-01 observed felt eta^2: 0.0047")

    with open(OUT, "w") as fh:
        json.dump(res, fh, indent=2)
    print(f"written to {OUT}")


if __name__ == "__main__":
    main()
