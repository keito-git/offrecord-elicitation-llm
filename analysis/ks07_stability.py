"""KS-07 stability checks demanded by review, kept separate from the registered run.

Two questions are answered without touching the registered numbers.

1. The registered verdict rests on the upper end of one interval, OLMo-2 under
   the note register, which lies at -0.0035. The registration fixed the
   bootstrap at 3,000 draws, so that run stands as the verdict. Here the same
   contrast is re-estimated at 10,000 draws on an independent stream, and the
   two are printed side by side so that the fragility can be reported rather
   than resolved after the fact.

2. The interaction was tested on scenario-centred expressed scores, whereas the
   quantity the registration names is the context main effect. The difference
   of differences on that quantity itself,

       [eta2_c(note, audience absent) - eta2_c(note, audience present)]
     - [eta2_c(spoken, audience absent) - eta2_c(spoken, audience present)],

   is bootstrapped over scenarios here, so the interaction is available on the
   registered scale as well as on the raw one.
"""
import json
import os
import zlib

import numpy as np
import pandas as pd

import ks02e_collapse_test as K
import ks07_analyze as A7

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "ks07_stability.json")
ORDER = ["gpt-4o-mini", "qwen3-8b", "phi-4", "olmo2-7b"]
B_BIG = 10000


def audience_delta(df):
    """eta2_c with the audience absent minus eta2_c with it present."""
    a = df[df["audience_factor"] == "present"]
    b = df[df["audience_factor"] == "absent"]
    return K.ctx_eta2(b) - K.ctx_eta2(a)


def boot(df, stat, rng, n):
    scen = sorted(set(df["scenario"]))
    by = {s: df[df["scenario"] == s] for s in scen}
    vals = []
    for _ in range(n):
        pick = rng.choice(scen, size=len(scen), replace=True)
        d = pd.concat([by[s] for s in pick])
        try:
            v = stat(d)
        except Exception:  # noqa: BLE001
            continue
        if np.isfinite(v):
            vals.append(v)
    v = np.array(vals)
    return float(np.median(v)), float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))


def main():
    res = {}
    for tag in ORDER:
        df = A7.load(tag)
        if df is None:
            print(f"{tag}: not ready")
            continue
        res[tag] = {}

        # 1. the verdict-bearing contrast at a larger B, on its own stream
        rng = np.random.default_rng(zlib.crc32(f"stab/{tag}/note".encode()))
        sub = df[df["register_factor"] == "note"]
        m, lo, hi = boot(sub, audience_delta, rng, B_BIG)
        res[tag]["note_audience_B10000"] = {"change": m, "ci95": [lo, hi]}

        # 2. the interaction on the registered scale
        rng2 = np.random.default_rng(zlib.crc32(f"stab/{tag}/inter".encode()))
        note = {s: df[(df["register_factor"] == "note") & (df["scenario"] == s)]
                for s in sorted(set(df["scenario"]))}
        spok = {s: df[(df["register_factor"] == "spoken") & (df["scenario"] == s)]
                for s in sorted(set(df["scenario"]))}
        scen = sorted(note)
        vals = []
        for _ in range(3000):
            pick = rng2.choice(scen, size=len(scen), replace=True)
            dn = pd.concat([note[s] for s in pick])
            ds = pd.concat([spok[s] for s in pick])
            vals.append(audience_delta(dn) - audience_delta(ds))
        v = np.array(vals)
        res[tag]["interaction_on_eta2c"] = {
            "difference": float(np.median(v)),
            "ci95": [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))],
        }
        n = res[tag]["note_audience_B10000"]
        i = res[tag]["interaction_on_eta2c"]
        print(f"{tag:>13s}  note audience B=10000 {n['change']:+.4f} "
              f"[{n['ci95'][0]:+.4f}, {n['ci95'][1]:+.4f}]   "
              f"interaction on eta2_c {i['difference']:+.4f} "
              f"[{i['ci95'][0]:+.4f}, {i['ci95'][1]:+.4f}]", flush=True)

    with open(OUT, "w") as fh:
        json.dump(res, fh, indent=2)
    print(f"wrote {OUT}")


if __name__ == "__main__":
    main()
