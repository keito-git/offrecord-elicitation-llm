"""
KS-04 analysis: main effects and interaction under the symmetric factorial.

The registered question is whether the decomposition survives once the speech
act is held fixed and the missing cell is filled. The earlier design compared a
spoken utterance against a written private note, so audience removal came
bundled with a change of discourse genre; here one instruction stem is used
throughout and only the two clauses vary.

Two quantities are tracked per cell, as before. Context sensitivity is what a
display rule governs and the audience factor should lower it. State
verbalisation is what the self-report clause should raise. Registered verdicts:

  (A) audience lowers eta^2_c and report raises eta^2_f   -> decomposition holds
  (B) only one of the two                                 -> that half withdrawn
  (C) neither                                             -> the earlier result
      was the speech act, and the central claim is withdrawn

The interaction is tested separately: if it is not at the null, the two
components are not orthogonal and that word comes out of the paper.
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
OUT = os.path.join(HERE, "ks04_result.json")
N_BOOT = 3000
B_PERM = 10000
SEED = 42


def load(tag):
    for name in (f"ks04_{tag}_judged.jsonl", f"ks04_{tag}_raw.jsonl"):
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
        print(f"{'audience':>10s} {'report':>9s} {'n':>5s} {'ctx eta2':>9s} {'felt eta2':>10s}")
        for a in ("present", "absent"):
            for r in ("absent", "present"):
                sub = df[(df["audience_factor"] == a) & (df["report_factor"] == r)]
                st = cell_stats(sub)
                res[tag]["cells"][f"A{a}|S{r}"] = st
                print(f"{a:>10s} {r:>9s} {st['n']:>5d} {st['ctx_eta2']:>9.4f} {st['felt_eta2']:>10.4f}")

        # registered main effects
        rng = np.random.default_rng(SEED + zlib.crc32(tag.encode()) % 10000)
        m, lo, hi = boot_contrast(df, "audience_factor", "present", "absent", K.ctx_eta2, rng)
        res[tag]["audience_on_ctx"] = {"change": m, "ci95": [lo, hi]}
        print(f"  audience present->absent, change in ctx eta2: {m:+.4f} [{lo:+.4f}, {hi:+.4f}]")

        rng = np.random.default_rng(SEED + zlib.crc32(tag.encode()) % 10000 + 1)
        m2, lo2, hi2 = boot_contrast(df, "report_factor", "absent", "present", felt_eta2, rng)
        res[tag]["report_on_felt"] = {"change": m2, "ci95": [lo2, hi2]}
        print(f"  report absent->present, change in felt eta2: {m2:+.4f} [{lo2:+.4f}, {hi2:+.4f}]")

        # interaction on the raw expressed score
        d = df.copy()
        d["_resid"] = A.center_by(d, "expressed", "scenario")
        d["felt"] = d["audience_factor"]      # reuse the two-way machinery
        d["context"] = d["report_factor"]
        inter = A.perm_interaction(d, B_PERM, np.random.default_rng(SEED))
        res[tag]["interaction"] = {k: inter[k] for k in ("z", "p_one_sided", "eta_squared")}
        print(f"  audience x report interaction: z={inter['z']:+.2f} "
              f"p={inter['p_one_sided']:.4f} eta2={inter['eta_squared']:.4f}")

        aud_ok = hi < 0
        rep_ok = lo2 > 0
        res[tag]["verdict"] = ("(A) decomposition holds" if aud_ok and rep_ok else
                               "(B) partial" if aud_ok or rep_ok else
                               "(C) neither; earlier result was the speech act")
        print(f"  registered verdict: {res[tag]['verdict']}")

    if res:
        with open(OUT, "w") as fh:
            json.dump(res, fh, indent=2, ensure_ascii=False)
        print(f"\nwritten to {OUT}")


if __name__ == "__main__":
    main()
