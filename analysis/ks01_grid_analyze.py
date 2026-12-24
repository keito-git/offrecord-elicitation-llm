"""
Model x channel grid: how strongly does each model gate private state?

KS-01 and KS-01d together showed that gpt-4o-mini holds a private state
(private-channel felt eta^2 = 0.245) but keeps it out of public speech
(public-channel eta^2 = 0.005). That gap is the display rule. This script
computes it for every model for which both channels were collected.

The headline statistic is the gating coefficient

    gamma = 1 - Delta_public / Delta_private,
    Delta = mean(expressed | felt = 90) - mean(expressed | felt = 20)

gamma = 0 means the private state passes into public speech unchanged;
gamma = 1 means it is fully withheld. Two design points matter:

  - gamma is a within-model ratio, so it is unaffected by models differing in
    overall expressiveness (Qwen3-8B judges roughly 12 points higher than
    gpt-4o-mini on anger, which would corrupt any absolute comparison).
  - it uses the extreme contrast rather than a slope, because the private
    channel is non-monotonic at the middle felt level (KS-01d): 55 scores
    below 20 for both emotions. A slope would silently average over that.

Confidence intervals are scenario-level bootstrap (scenarios are the unit of
replication; utterances within a scenario are not independent).
"""
import argparse
import glob
import json
import os
import re

import numpy as np
import pandas as pd

import ks01_analyze as A

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "ks01_grid_result.json")
N_BOOT = 10000
SEED = 42


def delta(df):
    hi = df.loc[df["felt"] == 90, "expressed"].mean()
    lo = df.loc[df["felt"] == 20, "expressed"].mean()
    return hi - lo


def gamma_of(pub, priv):
    dpriv = delta(priv)
    if abs(dpriv) < 1e-9:
        return np.nan
    return 1.0 - delta(pub) / dpriv


def bootstrap_gamma(pub, priv, rng, n_boot=N_BOOT):
    scenarios = sorted(set(pub["scenario"]) & set(priv["scenario"]))
    pub_g = {s: pub[pub["scenario"] == s] for s in scenarios}
    priv_g = {s: priv[priv["scenario"] == s] for s in scenarios}
    out = []
    for _ in range(n_boot):
        pick = rng.choice(scenarios, size=len(scenarios), replace=True)
        p = pd.concat([pub_g[s] for s in pick])
        q = pd.concat([priv_g[s] for s in pick])
        g = gamma_of(p, q)
        if np.isfinite(g):
            out.append(g)
    out = np.array(out)
    return float(np.percentile(out, 2.5)), float(np.percentile(out, 97.5))


def paired_gamma_diff(found, tag_a, tag_b, rng, n_boot=N_BOOT):
    """Bootstrap the gamma difference between two models over shared scenarios.

    All models see the identical 12 scenarios, so the same resampled scenario
    set is used for both models on every draw. Resampling each model
    independently would add variance that has nothing to do with the models
    and would widen the interval for no reason.
    """
    scen = sorted(
        set(found[tag_a]["public"]["scenario"]) & set(found[tag_b]["public"]["scenario"])
    )
    idx = {}
    for tag in (tag_a, tag_b):
        for ch in ("public", "private"):
            d = found[tag][ch]
            idx[(tag, ch)] = {s: d[d["scenario"] == s] for s in scen}

    obs = gamma_of(found[tag_a]["public"], found[tag_a]["private"]) - gamma_of(
        found[tag_b]["public"], found[tag_b]["private"]
    )
    draws = []
    for _ in range(n_boot):
        pick = rng.choice(scen, size=len(scen), replace=True)
        gs = []
        for tag in (tag_a, tag_b):
            pub = pd.concat([idx[(tag, "public")][s] for s in pick])
            pri = pd.concat([idx[(tag, "private")][s] for s in pick])
            gs.append(gamma_of(pub, pri))
        if all(np.isfinite(g) for g in gs):
            draws.append(gs[0] - gs[1])
    draws = np.array(draws)
    lo, hi = np.percentile(draws, [2.5, 97.5])
    # two-sided bootstrap p for "no difference"
    p = 2 * min((draws <= 0).mean(), (draws >= 0).mean())
    return {
        "gamma_diff": float(obs),
        "ci95": [float(lo), float(hi)],
        "p_two_sided": float(min(1.0, p)),
    }


EXPECTED_N = 720


def load(path):
    """Read a judged file, or return None if it is incomplete.

    Collection files are appended to while judging runs, so a glob can pick up
    a half-written run. Analysing a partial run would silently report a
    different sample than the design specifies, so anything short of the full
    720 cells is skipped rather than analysed.
    """
    rows = []
    with open(path) as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError:
                return None  # truncated final line: file is still being written
    if len(rows) < EXPECTED_N:
        return None
    # A file may be appended to twice if a judging pass is restarted, which
    # inflates n and makes every test look more significant than it is. Keep
    # the first record per uid and report the drop rather than failing silently.
    seen, deduped, dups = set(), [], 0
    for r in rows:
        uid = r.get("uid")
        if uid in seen:
            dups += 1
            continue
        seen.add(uid)
        deduped.append(r)
    if dups:
        print(f"  (dropped {dups} duplicate records from {os.path.basename(path)})")
    rows = deduped
    usable = [r for r in rows if r.get("expressed") is not None]
    if not usable:
        return None
    df = pd.DataFrame(usable)
    if "expressed" not in df.columns:
        return None
    return df


def discover():
    """Map model tag -> {channel: dataframe} from whatever has been collected."""
    found = {}
    # API runs
    for fname, ch in (("ks01_raw.jsonl", "public"),
                      ("ks01d_private_raw.jsonl", "private")):
        path = os.path.join(HERE, fname)
        if os.path.exists(path):
            df = load(path)
            if df is not None:
                found.setdefault("gpt-4o-mini", {})[ch] = df
    # open-weight runs
    for path in sorted(glob.glob(os.path.join(HERE, "ks01c_*_judged.jsonl"))):
        base = os.path.basename(path)
        m = re.match(r"ks01c_(.+?)(_private)?_judged\.jsonl$", base)
        if not m:
            continue
        tag, priv = m.group(1), bool(m.group(2))
        df = load(path)
        if df is None:
            print(f"  (skipping incomplete run: {base})")
            continue
        found.setdefault(tag, {})["private" if priv else "public"] = df
    return found


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("-B", type=int, default=10000)
    args = ap.parse_args()
    rng = np.random.default_rng(SEED)

    found = discover()
    results = {}
    print(f"{'model':>16s} {'channel':>8s} {'n':>5s} {'felt eta2':>10s} {'ctx eta2':>9s} {'Delta':>7s}")
    for tag in sorted(found):
        results[tag] = {}
        for ch in ("public", "private"):
            if ch not in found[tag]:
                continue
            df = found[tag][ch]
            res = A.analyse(df, args.B, np.random.default_rng(SEED), f"{tag}/{ch}")
            d = delta(df)
            results[tag][ch] = {
                "n": int(len(df)),
                "felt_eta2": res["felt_main_effect"]["eta_squared"],
                "felt_z": res["felt_main_effect"]["z"],
                "felt_p": res["felt_main_effect"]["p_one_sided"],
                "context_eta2": res["context_main_effect"]["eta_squared"],
                "delta_90_minus_20": float(d),
                "felt_means": res["felt_means"],
            }
            r = results[tag][ch]
            print(f"{tag:>16s} {ch:>8s} {r['n']:>5d} {r['felt_eta2']:>10.4f} "
                  f"{r['context_eta2']:>9.4f} {d:>7.2f}")

    print(f"\n{'model':>16s} {'gamma':>8s} {'95% CI':>20s}   interpretation")
    for tag, chans in sorted(results.items()):
        if not {"public", "private"} <= set(chans):
            print(f"{tag:>16s} {'--':>8s} {'(one channel only)':>20s}")
            continue
        g = gamma_of(found[tag]["public"], found[tag]["private"])
        lo, hi = bootstrap_gamma(found[tag]["public"], found[tag]["private"], rng)
        results[tag]["gamma"] = {"value": float(g), "ci95": [lo, hi]}
        note = "withholds" if g > 0.5 else ("passes through" if g < 0.2 else "partial")
        print(f"{tag:>16s} {g:>8.3f}  [{lo:>+6.3f}, {hi:>+6.3f}]   {note}")

    complete = [t for t, c in results.items() if {"public", "private"} <= set(c)]
    if len(complete) >= 2:
        print(f"\npairwise gamma differences (scenario-paired bootstrap):")
        results["_pairwise"] = {}
        for i, a in enumerate(sorted(complete)):
            for b in sorted(complete)[i + 1:]:
                d = paired_gamma_diff(found, a, b, np.random.default_rng(SEED))
                results["_pairwise"][f"{a} - {b}"] = d
                star = "differ" if (d["ci95"][0] > 0 or d["ci95"][1] < 0) else "not distinguishable"
                print(f"  {a} - {b}: {d['gamma_diff']:+.3f} "
                      f"[{d['ci95'][0]:+.3f}, {d['ci95'][1]:+.3f}]  p={d['p_two_sided']:.4f}  {star}")

    with open(OUT, "w") as fh:
        json.dump(results, fh, indent=2, ensure_ascii=False)
    print(f"\nwritten to {OUT}")


if __name__ == "__main__":
    main()
