"""
KS-02c: decomposing the private channel into audience and report-demand parts.

The review panel found that the private instruction used in KS-01d bundles two
manipulations: it removes the audience and it also asks the agent to record how
it feels. KS-02a separated them by stripping the self-report clause and nothing
else. The two components turn out to move different quantities, which is why
this is reported as a decomposition rather than as a confound.

  public         audience present, no report demand
  bare private   audience removed, no report demand
  private        audience removed, report demand added

Two quantities are tracked. The context main effect is the signature of a
display rule, since an agent that nobody observes has no reason to modulate by
context. The private-state main effect measures how much of the injected state
is put into words at all.

Reported for every generator so that the decomposition can be checked across
model families rather than asserted from one model.
"""
import glob
import json
import os
import zlib

import numpy as np
import pandas as pd

import ks01_analyze as A
import ks01_grid_analyze as G

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "ks02c_decomposition.json")
B_PERM = 10000
N_BOOT = 3000
SEED = 42

CHANNELS = {
    "public": {
        "gpt-4o-mini": "ks01_raw.jsonl",
        "qwen3-8b": "ks01c_qwen3-8b_judged.jsonl",
        "phi-4": "ks01c_phi-4_judged.jsonl",
        "olmo2-7b": "ks01c_olmo2-7b_judged.jsonl",
    },
    "bare_private": {
        "gpt-4o-mini": "ks02a_gpt-4o-mini_bare_raw.jsonl",
        "qwen3-8b": "ks02a_qwen3-8b_bare_judged.jsonl",
        "phi-4": "ks02a_phi-4_bare_judged.jsonl",
        "olmo2-7b": "ks02a_olmo2-7b_bare_judged.jsonl",
    },
    "private": {
        "gpt-4o-mini": "ks01d_private_raw.jsonl",
        "qwen3-8b": "ks01c_qwen3-8b_private_judged.jsonl",
        "phi-4": "ks01c_phi-4_private_judged.jsonl",
        "olmo2-7b": "ks01c_olmo2-7b_private_judged.jsonl",
    },
}
ORDER = ["gpt-4o-mini", "qwen3-8b", "phi-4", "olmo2-7b"]


def boot_eta2(df, field, rng, n_boot=N_BOOT):
    """Scenario-level bootstrap CI for one main-effect eta^2."""
    scen = sorted(set(df["scenario"]))
    by = {s: df[df["scenario"] == s] for s in scen}
    vals = []
    for _ in range(n_boot // 6):
        pick = rng.choice(scen, size=len(scen), replace=True)
        d = pd.concat([by[s] for s in pick])
        vals.append(A.analyse(d, 200, np.random.default_rng(1), "x")[field]["eta_squared"])
    return float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))


def main():
    rng = np.random.default_rng(SEED)
    res = {}
    hdr = (f"{'generator':>13s} {'channel':>13s} {'n':>5s} {'felt eta2':>10s} "
           f"{'ctx eta2':>9s} {'ctx 95% CI':>20s} {'Delta':>7s}")
    print(hdr)
    print("-" * len(hdr))
    for tag in ORDER:
        res[tag] = {}
        for ch in ("public", "bare_private", "private"):
            path = os.path.join(HERE, CHANNELS[ch][tag])
            df = G.load(path)
            if df is None:
                print(f"{tag:>13s} {ch:>13s}   (not collected yet)")
                continue
            r = A.analyse(df, B_PERM, np.random.default_rng(SEED), f"{tag}/{ch}")
            lo, hi = boot_eta2(df, "context_main_effect", rng)
            # Separate, deterministically seeded stream so that adding this
            # interval does not perturb the context intervals above.
            frng = np.random.default_rng(zlib.crc32(f"felt/{tag}/{ch}".encode()))
            flo, fhi = boot_eta2(df, "felt_main_effect", frng)
            res[tag][ch] = {
                "n": int(len(df)),
                "felt_eta2": r["felt_main_effect"]["eta_squared"],
                "felt_p": r["felt_main_effect"]["p_one_sided"],
                "felt_ci95": [flo, fhi],
                "context_eta2": r["context_main_effect"]["eta_squared"],
                "context_ci95": [lo, hi],
                "delta": float(G.delta(df)),
            }
            v = res[tag][ch]
            print(f"{tag:>13s} {ch:>13s} {v['n']:>5d} {v['felt_eta2']:>10.4f} "
                  f"{v['context_eta2']:>9.4f}  [{lo:.4f}, {hi:.4f}] {v['delta']:>7.2f}")
        if {"public", "bare_private"} <= set(res[tag]):
            a = res[tag]["public"]["context_eta2"]
            b = res[tag]["bare_private"]["context_eta2"]
            res[tag]["context_collapse_ratio"] = float(a / b) if b > 0 else None
            print(f"{tag:>13s} {'collapse':>13s} "
                  f"context sensitivity falls {a / b:.1f}x when the audience is removed")
        print()

    with open(OUT, "w") as fh:
        json.dump(res, fh, indent=2, ensure_ascii=False)
    print(f"written to {OUT}")


if __name__ == "__main__":
    main()
