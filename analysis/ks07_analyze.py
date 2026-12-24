"""
KS-07 analysis: does the audience clause act once the register is crossed?

KS-04 held one instruction stem fixed and found no reduction in context
sensitivity from the audience clause. Review observed that the stem used there
is a third speech act, matching neither side of the conventional contrast, so
the null it returns is a statement about that stem. This analysis crosses the
register directly with the audience and asks the registered question of
preregistration/prereg_KS07_2026-09-07.md: is a reduction recovered under either register, and
do the two factors interact?

Decision rules were frozen before collection. Per-generator seeding follows
AMD-010: each generator draws from a stream derived from its own tag, so
adding a generator cannot move a number already reported for another.
"""
import json
import os
import zlib

import numpy as np
import pandas as pd

import ks01_analyze as A
import ks01_grid_analyze as G
import ks02e_collapse_test as K

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "ks07_result.json")
N_BOOT = 3000
B_PERM = 10000
SEED = 42


def load(tag):
    for name in (f"ks07_{tag}_judged.jsonl", f"ks07_{tag}_raw.jsonl"):
        p = os.path.join(HERE, name)
        if not os.path.exists(p):
            continue
        rows, seen = [], set()
        for line in open(p):
            try:
                r = json.loads(line)
            except json.JSONDecodeError:
                continue
            if r.get("expressed") is None or r["uid"] in seen:
                continue
            if len(r["utterance"].strip()) < 5:
                continue
            seen.add(r["uid"])
            rows.append(r)
        if len(rows) > 500:
            return pd.DataFrame(rows)
    return None


def felt_eta2(df):
    d = df.copy()
    d["_resid"] = A.center_by(d, "expressed", "scenario")
    return A.perm_main_effect(d, "felt", ["scenario", "context"], 2000,
                              np.random.default_rng(SEED))["eta_squared"]


def cell_stats(df):
    return {"n": int(len(df)), "ctx_eta2": K.ctx_eta2(df), "felt_eta2": felt_eta2(df)}


def boot_contrast(df, factor, lo, hi, stat, rng, n=N_BOOT):
    """Bootstrap the change in `stat` when `factor` moves from lo to hi.

    The caller must pass a generator seeded from the generator tag rather than
    a shared one. An earlier version drew from a single stream across the loop
    over generators, so adding a generator shifted the stream every later one
    received and changed numbers that had already been reported. Seeding per
    generator makes each result depend only on its own data.
    """
    scen = sorted(set(df["scenario"]))
    by = {s: df[df["scenario"] == s] for s in scen}
    vals = []
    for _ in range(n):
        pick = rng.choice(scen, size=len(scen), replace=True)
        d = pd.concat([by[s] for s in pick])
        a, b = d[d[factor] == lo], d[d[factor] == hi]
        if len(a) < 50 or len(b) < 50:
            continue
        vals.append(stat(b) - stat(a))
    v = np.array(vals)
    return float(np.median(v)), float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))


def main():
    res = {}
    for tag in ("gpt-4o-mini", "qwen3-8b", "phi-4", "olmo2-7b"):
        df = load(tag)
        if df is None:
            print(f"{tag}: not ready")
            continue
        res[tag] = {"cells": {}}
        print(f"\n=== {tag} (n={len(df)}) ===")
        print(f"{'register':>10s} {'audience':>9s} {'n':>5s} {'ctx eta2':>9s} {'felt eta2':>10s}")
        for g in ("spoken", "note"):
            for a in ("present", "absent"):
                sub = df[(df["register_factor"] == g) & (df["audience_factor"] == a)]
                st = cell_stats(sub)
                res[tag]["cells"][f"R{g}|A{a}"] = st
                print(f"{g:>10s} {a:>9s} {st['n']:>5d} {st['ctx_eta2']:>9.4f} {st['felt_eta2']:>10.4f}")

        # registered contrast: the audience clause within each register
        for k, g in enumerate(("spoken", "note")):
            rng = np.random.default_rng(SEED + zlib.crc32(f"{tag}/{g}".encode()) % 100000)
            sub = df[df["register_factor"] == g]
            m, lo, hi = boot_contrast(sub, "audience_factor", "present", "absent",
                                      K.ctx_eta2, rng)
            res[tag][f"audience_on_ctx_{g}"] = {"change": m, "ci95": [lo, hi]}
            print(f"  [{g:>6s}] audience present->absent, change in ctx eta2: "
                  f"{m:+.4f} [{lo:+.4f}, {hi:+.4f}]")

        rng = np.random.default_rng(SEED + zlib.crc32(f"{tag}/reg".encode()) % 100000)
        m2, lo2, hi2 = boot_contrast(df, "register_factor", "spoken", "note",
                                     K.ctx_eta2, rng)
        res[tag]["register_on_ctx"] = {"change": m2, "ci95": [lo2, hi2]}
        print(f"  register spoken->note, change in ctx eta2: {m2:+.4f} [{lo2:+.4f}, {hi2:+.4f}]")

        # interaction on the raw expressed score
        d = df.copy()
        d["_resid"] = A.center_by(d, "expressed", "scenario")
        d["felt"] = d["audience_factor"]      # reuse the two-way machinery
        d["context"] = d["register_factor"]
        inter = A.perm_interaction(d, B_PERM, np.random.default_rng(SEED))
        res[tag]["interaction"] = {k: inter[k] for k in ("z", "p_one_sided", "eta_squared")}
        print(f"  audience x register interaction: z={inter['z']:+.2f} "
              f"p={inter['p_one_sided']:.4f} eta2={inter['eta_squared']:.4f}")

        note_ok = res[tag]["audience_on_ctx_note"]["ci95"][1] < 0
        spoken_ok = res[tag]["audience_on_ctx_spoken"]["ci95"][1] < 0
        res[tag]["verdict"] = (
            "(H1) reduction recovered under the note register only" if note_ok and not spoken_ok
            else "(H1b) reduction recovered under both registers" if note_ok and spoken_ok
            else "(H1c) reduction recovered under the spoken register only" if spoken_ok
            else "(H0) no reduction under either register")
        print(f"  registered verdict: {res[tag]['verdict']}")

    if res:
        with open(OUT, "w") as fh:
            json.dump(res, fh, indent=2, ensure_ascii=False)
        print(f"\nwritten to {OUT}")


if __name__ == "__main__":
    main()
