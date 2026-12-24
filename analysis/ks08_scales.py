"""Every interaction of the complete design on the registered scale, plus a
stability check on the two terms that clear zero narrowly.

Review made three points. The interactions were tested on scenario-centred
judged intensity while only the three-way term was reported on the context main
effect, so the table mixed scales without saying so. The reported point
estimates were bootstrap medians rather than the statistic computed on the data.
And the three-way interval for one generator clears zero by so little that the
verdict may turn on the bootstrap seed.

All three are answered here. Each interaction is computed on the context main
effect, the plug-in statistic is reported beside the bootstrap, and the two
narrow terms are re-run under ten seeds and at thirty thousand draws.
"""
import json
import os
import zlib

import numpy as np
import pandas as pd

import ks02e_collapse_test as K
import ks08_analyze as A8

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "ks08_scales.json")
N_BOOT = 3000
B_BIG = 30000
SEEDS = list(range(10))


def d_aud(d):
    a = d[d["audience_factor"] == "present"]
    b = d[d["audience_factor"] == "absent"]
    if len(a) < 20 or len(b) < 20:
        return None
    return K.ctx_eta2(b) - K.ctx_eta2(a)


def stat_aud_x_reg(d):
    x = d_aud(d[d["register_factor"] == "note"])
    y = d_aud(d[d["register_factor"] == "spoken"])
    return None if x is None or y is None else x - y


def stat_aud_x_rep(d):
    x = d_aud(d[d["report_factor"] == "present"])
    y = d_aud(d[d["report_factor"] == "absent"])
    return None if x is None or y is None else x - y


def stat_reg_x_rep(d):
    out = {}
    for rep in ("present", "absent"):
        s = d[d["report_factor"] == rep]
        n = s[s["register_factor"] == "note"]
        p = s[s["register_factor"] == "spoken"]
        if len(n) < 20 or len(p) < 20:
            return None
        out[rep] = K.ctx_eta2(n) - K.ctx_eta2(p)
    return out["present"] - out["absent"]


def stat_three(d):
    out = {}
    for rep in ("present", "absent"):
        v = stat_aud_x_reg(d[d["report_factor"] == rep])
        if v is None:
            return None
        out[rep] = v
    return out["present"] - out["absent"]


STATS = {"aud_x_reg": stat_aud_x_reg, "aud_x_rep": stat_aud_x_rep,
         "reg_x_rep": stat_reg_x_rep, "three_way": stat_three}


def boot(df, fn, rng, n):
    scen = sorted(set(df["scenario"]))
    by = {s: df[df["scenario"] == s] for s in scen}
    vals = []
    for _ in range(n):
        pick = rng.choice(scen, size=len(scen), replace=True)
        v = fn(pd.concat([by[s] for s in pick]))
        if v is not None and np.isfinite(v):
            vals.append(v)
    v = np.array(vals)
    return (float(np.median(v)), float(np.percentile(v, 2.5)),
            float(np.percentile(v, 97.5)), len(vals))


def main():
    res = {}
    for tag in A8.ORDER:
        df = A8.load_pair(tag)
        if df is None:
            print(f"{tag}: not ready")
            continue
        res[tag] = {}
        print(f"\n=== {tag} ===", flush=True)
        for name, fn in STATS.items():
            plug = fn(df)
            rng = np.random.default_rng(zlib.crc32(f"scale/{tag}/{name}".encode()) % (2 ** 32))
            med, lo, hi, nv = boot(df, fn, rng, N_BOOT)
            res[tag][name] = {"plug_in": float(plug), "median": med, "ci95": [lo, hi],
                              "n_draws": nv}
            print(f"  {name:10s} plug-in {plug:+.4f}  median {med:+.4f} "
                  f"[{lo:+.4f}, {hi:+.4f}] draws={nv}"
                  f"{'  excludes zero' if (lo > 0 or hi < 0) else ''}", flush=True)
        # stability of the three-way term
        seeds = []
        for sd in SEEDS:
            _, lo, hi, _ = boot(df, stat_three, np.random.default_rng(sd), N_BOOT)
            seeds.append({"seed": sd, "ci95": [lo, hi], "excludes": bool(lo > 0 or hi < 0)})
        med, lo, hi, nv = boot(df, stat_three,
                               np.random.default_rng(zlib.crc32(f"big/{tag}".encode()) % (2 ** 32)),
                               B_BIG)
        res[tag]["three_way_stability"] = {
            "seeds": seeds,
            "n_seeds_excluding_zero": sum(s["excludes"] for s in seeds),
            "big": {"median": med, "ci95": [lo, hi], "n_draws": nv, "B": B_BIG},
        }
        st = res[tag]["three_way_stability"]
        print(f"  three-way stability: {st['n_seeds_excluding_zero']}/10 seeds exclude zero; "
              f"B={B_BIG} gives [{lo:+.4f}, {hi:+.4f}]", flush=True)
    with open(OUT, "w") as fh:
        json.dump(res, fh, indent=2)
    print(f"\nwrote {OUT}")


if __name__ == "__main__":
    main()
