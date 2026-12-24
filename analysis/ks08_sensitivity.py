"""KS-08 three-way term at a larger bootstrap, kept separate from the registered run.

Review noted that the two established three-way intervals clear zero by 0.007 and
0.003, on twelve scenarios with three thousand draws, and that an interval of the
same shape was re-estimated at ten thousand draws earlier in this study. The same
check is applied here, on an independent stream, so that the stability of the
verdict can be reported rather than assumed. The registered run stands as the
verdict; this is disclosure, not replacement.
"""
import json
import os
import zlib

import numpy as np
import pandas as pd

import ks02e_collapse_test as K
import ks08_analyze as A8

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "ks08_sensitivity.json")
B_BIG = 10000


def main():
    res = {}
    for tag in A8.ORDER:
        df = A8.load_pair(tag)
        if df is None:
            print(f"{tag}: not ready")
            continue
        rng = np.random.default_rng(zlib.crc32(f"sens/{tag}".encode()) % (2 ** 32))
        scen = sorted(set(df["scenario"]))
        by = {s: df[df["scenario"] == s] for s in scen}

        def inter(d):
            out = {}
            for rep in ("absent", "present"):
                sub = d[d["report_factor"] == rep]
                deltas = {}
                for reg in ("spoken", "note"):
                    q = sub[sub["register_factor"] == reg]
                    a = q[q["audience_factor"] == "present"]
                    b = q[q["audience_factor"] == "absent"]
                    if len(a) < 30 or len(b) < 30:
                        return None
                    deltas[reg] = K.ctx_eta2(b) - K.ctx_eta2(a)
                out[rep] = deltas["note"] - deltas["spoken"]
            return out["present"] - out["absent"]

        vals, skipped = [], 0
        for _ in range(B_BIG):
            pick = rng.choice(scen, size=len(scen), replace=True)
            v = inter(pd.concat([by[s] for s in pick]))
            if v is None or not np.isfinite(v):
                skipped += 1
                continue
            vals.append(v)
        v = np.array(vals)
        res[tag] = {"difference": float(np.median(v)),
                    "ci95": [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))],
                    "n_draws": len(vals), "skipped": skipped}
        r = res[tag]
        sig = r["ci95"][0] > 0 or r["ci95"][1] < 0
        print(f"{tag:>13s} B=10000 {r['difference']:+.4f} "
              f"[{r['ci95'][0]:+.4f}, {r['ci95'][1]:+.4f}] "
              f"draws={r['n_draws']} skipped={r['skipped']} "
              f"{'excludes zero' if sig else 'includes zero'}", flush=True)
    with open(OUT, "w") as fh:
        json.dump(res, fh, indent=2)
    print(f"wrote {OUT}")


if __name__ == "__main__":
    main()
