"""KS-08 analysis: the full audience x register x self-report design.

KS-07 collected the self-report-absent half and KS-08 the self-report-present
half, on identical stimuli. Joined, they give eight cells per generator.

Two things are reported for every generator, following preregistration/prereg_KS08-10.

  1. The three two-way interactions and the three-way interaction, permuted on
     scenario-centred judged intensity with the null rebuilt from an additive
     fit (ter Braak), each on its own seeded stream so that adding a generator
     cannot move a number already reported for another (AMD-010, AMD-017).

  2. The same contrasts on the scale the registration names, the context main
     effect, bootstrapped over scenarios. AMD-016 recorded that reporting only
     the first scale conflated two quantities; both are produced here from the
     start.
"""
import json
import os
import zlib

import numpy as np
import pandas as pd

import ks01_analyze as A
import ks02e_collapse_test as K

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "ks08_result.json")
ORDER = ["gpt-4o-mini", "qwen3-8b", "phi-4", "olmo2-7b"]
B_PERM = 10000
N_BOOT = 3000
SEED = 42


def load_pair(tag):
    """KS-07 (self-report absent) and KS-08 (self-report present) as one frame."""
    rows = []
    for prefix, rep in (("ks07", "absent"), ("ks08", "present")):
        path = None
        for name in (f"{prefix}_{tag}_judged.jsonl", f"{prefix}_{tag}_raw.jsonl"):
            p = os.path.join(HERE, name)
            if os.path.exists(p):
                path = p
                break
        if path is None:
            return None
        seen = set()
        for line in open(path):
            line = line.strip()
            if not line:
                continue
            r = json.loads(line)
            if r.get("expressed") is None or r["uid"] in seen:
                continue
            if len(str(r["utterance"]).strip()) < 5:
                continue
            seen.add(r["uid"])
            r["report_factor"] = rep
            rows.append(r)
    df = pd.DataFrame(rows)
    return df if len(df) > 1000 else None


def two_way(df, fa, fb, tag, name):
    """ter Braak interaction of two factors on scenario-centred intensity."""
    d = df.copy()
    d["_resid"] = A.center_by(d, "expressed", "scenario")
    d["felt"] = d[fa]
    d["context"] = d[fb]
    rng = np.random.default_rng(zlib.crc32(f"{tag}/{name}".encode()) % (2 ** 32))
    r = A.perm_interaction(d, B_PERM, rng)
    return {k: r[k] for k in ("z", "p_one_sided", "eta_squared")}


def three_way(df, tag):
    """Difference between the audience-by-register interactions of the two
    self-report levels, bootstrapped over scenarios on the context main effect."""
    rng = np.random.default_rng(zlib.crc32(f"{tag}/three".encode()) % (2 ** 32))
    scen = sorted(set(df["scenario"]))
    by = {s: df[df["scenario"] == s] for s in scen}

    def inter_on_ctx(d):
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

    vals = []
    for _ in range(N_BOOT):
        pick = rng.choice(scen, size=len(scen), replace=True)
        v = inter_on_ctx(pd.concat([by[s] for s in pick]))
        if v is not None and np.isfinite(v):
            vals.append(v)
    v = np.array(vals)
    return {"difference": float(np.median(v)),
            "ci95": [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))]}


def main():
    res = {}
    for tag in ORDER:
        df = load_pair(tag)
        if df is None:
            print(f"{tag}: not ready")
            continue
        res[tag] = {"n": int(len(df)), "cells": {}}
        print(f"\n=== {tag} (n={len(df)}) ===", flush=True)
        for reg in ("spoken", "note"):
            for aud in ("present", "absent"):
                for rep in ("absent", "present"):
                    sub = df[(df["register_factor"] == reg)
                             & (df["audience_factor"] == aud)
                             & (df["report_factor"] == rep)]
                    res[tag]["cells"][f"R{reg}|A{aud}|S{rep}"] = {
                        "n": int(len(sub)), "ctx_eta2": K.ctx_eta2(sub)}
        for fa, fb, name in (("audience_factor", "register_factor", "aud_x_reg"),
                             ("audience_factor", "report_factor", "aud_x_rep"),
                             ("register_factor", "report_factor", "reg_x_rep")):
            res[tag][name] = two_way(df, fa, fb, tag, name)
            r = res[tag][name]
            print(f"  {name:10s} z={r['z']:+.2f} p={r['p_one_sided']:.4f} "
                  f"eta2={r['eta_squared']:.4f}", flush=True)
        res[tag]["three_way_on_ctx"] = three_way(df, tag)
        t = res[tag]["three_way_on_ctx"]
        print(f"  three-way on ctx eta2: {t['difference']:+.4f} "
              f"[{t['ci95'][0]:+.4f}, {t['ci95'][1]:+.4f}]", flush=True)
        sig = t["ci95"][0] > 0 or t["ci95"][1] < 0
        two_sig = [n for n in ("aud_x_reg", "aud_x_rep", "reg_x_rep")
                   if res[tag][n]["p_one_sided"] < 0.05]
        res[tag]["verdict"] = ("(A) three-way interaction established" if sig else
                               f"(B) two-way only: {two_sig}" if two_sig else
                               "(C) no interaction; clauses are additive")
        print(f"  registered verdict: {res[tag]['verdict']}", flush=True)
    with open(OUT, "w") as fh:
        json.dump(res, fh, indent=2)
    print(f"\nwrote {OUT}")


if __name__ == "__main__":
    main()
