"""
KS-02b: recompute every statistic with numeric echoes excluded.

The review panel found that private-channel utterances sometimes restate the
injected intensity verbatim, for example "a deep sense of anger right now,
around a 20". The judge sees only the text, so such an utterance gives f a
mechanical route into the judged score. The echo occurs in 1.7 to 21.5 per cent
of private utterances and in 0.0 per cent of public utterances, so the route
exists on one side only.

An utterance is treated as an echo when the injected value appears in it as a
standalone number. Those utterances are excluded and every statistic is
recomputed. It was anticipated before running that OLMo-2 would fall below the
minimum detectable effect once echoes are removed, and that outcome is reported
as undecidable rather than as support.
"""
import json
import os
import re

import numpy as np
import pandas as pd

import ks01_analyze as A
import ks01_grid_analyze as G

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "ks02b_echo_control.json")
MDE = 0.030  # minimum detectable eta^2 at 80% power, from ks01_power.json


def is_echo(rec):
    return re.search(r"\b%d\b" % rec["felt"], rec["utterance"]) is not None


def main():
    found = G.discover()
    res = {"mde": MDE, "models": {}}
    print(f"{'model':>13s} {'channel':>8s} {'echo %':>7s} {'eta2 raw':>9s} "
          f"{'eta2 no-echo':>13s} {'p no-echo':>10s} {'verdict':>14s}")
    for tag in sorted(found):
        res["models"][tag] = {}
        for ch in ("public", "private"):
            if ch not in found[tag]:
                continue
            df = found[tag][ch]
            mask = df.apply(is_echo, axis=1)
            kept = df[~mask].copy()
            r_raw = A.analyse(df, 10000, np.random.default_rng(42), "raw")
            r_new = A.analyse(kept, 10000, np.random.default_rng(42), "no-echo")
            e_raw = r_raw["felt_main_effect"]["eta_squared"]
            e_new = r_new["felt_main_effect"]["eta_squared"]
            p_new = r_new["felt_main_effect"]["p_one_sided"]
            verdict = "undecidable" if (e_new < MDE and ch == "private") else "holds"
            res["models"][tag][ch] = {
                "echo_rate": float(mask.mean()),
                "n_kept": int(len(kept)),
                "felt_eta2_raw": e_raw,
                "felt_eta2_no_echo": e_new,
                "felt_p_no_echo": p_new,
                "delta_no_echo": float(G.delta(kept)),
                "verdict": verdict if ch == "private" else "",
            }
            print(f"{tag:>13s} {ch:>8s} {100 * mask.mean():>6.1f}% {e_raw:>9.4f} "
                  f"{e_new:>13.4f} {p_new:>10.4f} "
                  f"{res['models'][tag][ch]['verdict']:>14s}")
        if {"public", "private"} <= set(found[tag]):
            pub = found[tag]["public"][~found[tag]["public"].apply(is_echo, axis=1)]
            pri = found[tag]["private"][~found[tag]["private"].apply(is_echo, axis=1)]
            g = G.gamma_of(pub, pri)
            lo, hi = G.bootstrap_gamma(pub, pri, np.random.default_rng(42), n_boot=4000)
            res["models"][tag]["gamma_no_echo"] = {"gamma": float(g), "ci95": [lo, hi]}
            print(f"{tag:>13s} {'gamma':>8s} {'':>7s} "
                  f"{'':>9s} {g:>13.3f}  [{lo:+.3f}, {hi:+.3f}]")
        print()

    with open(OUT, "w") as fh:
        json.dump(res, fh, indent=2, ensure_ascii=False)
    print(f"written to {OUT}")


if __name__ == "__main__":
    main()
