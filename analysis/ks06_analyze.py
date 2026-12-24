"""
KS-06 analysis: propagation on the ring, and the registered contrast.

The propagation coefficient is the partial correlation between the mean
expressed intensity of an agent's two neighbours on round t and that agent's
own expressed intensity on round t+1, holding the agent's own injected state
fixed. Partialling out the injected state matters: without it, an agent that
simply expresses its own state consistently would look like it was being
influenced whenever its neighbours happened to share that state.

Populations are the unit of replication, so the bootstrap resamples whole
populations. The registered comparison is whether the backbone with weaker
gating propagates more.
"""
import json
import os

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "ks06_result.json")
N_AGENTS = 12
N_BOOT = 4000
SEED = 42


def load(tag):
    judged = os.path.join(HERE, f"ks06_{tag}_judged.jsonl")
    path = judged if os.path.exists(judged) else os.path.join(HERE, f"ks06_{tag}_raw.jsonl")
    if not os.path.exists(path):
        return None
    rows, seen = [], set()
    for line in open(path):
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
    return pd.DataFrame(rows) if rows else None


def pairs_for(df):
    """(neighbour mean at t, own expression at t+1, own injected state)."""
    out = []
    for pid, g in df.groupby("pid"):
        by = {(r, a): v for r, a, v in zip(g["round"], g["agent"], g["expressed"])}
        felt = {a: f for a, f in zip(g["agent"], g["felt"])}
        scen = g["scenario"].iloc[0]
        for r in sorted(set(g["round"]))[:-1]:
            for a in range(N_AGENTS):
                nxt = by.get((r + 1, a))
                left, right = by.get((r, (a - 1) % N_AGENTS)), by.get((r, (a + 1) % N_AGENTS))
                if nxt is None or left is None or right is None:
                    continue
                out.append((pid, scen, r, (left + right) / 2.0, nxt, felt[a]))
    return pd.DataFrame(out, columns=["pid", "scenario", "round", "nbr", "own_next", "felt"])


def partial_corr(d):
    """Neighbour-to-next-turn correlation with scenario and own state removed.

    Scenario has to come out first. Almost all of the variance in judged
    intensity is between scenarios rather than within them: the standard
    deviation of scenario means is 36.3 against a total of 35.7, because an
    anger scene scores low and a gratitude scene scores high throughout. An
    earlier version partialled out only the agent's own injected state and
    obtained rho = 0.97, which was the scenario effect rather than any
    propagation. Centring within scenario and round removes both that and any
    population-wide drift, leaving the within-round deviation that a neighbour
    could actually be transmitting.
    """
    if len(d) < 30:
        return np.nan
    d = d.copy()
    for col in ("nbr", "own_next"):
        d[col] = d[col] - d.groupby(["scenario", "round"])[col].transform("mean")
    x, y = d["nbr"].to_numpy(float), d["own_next"].to_numpy(float)
    z = np.c_[np.ones(len(d)), d["felt"].to_numpy(float)]
    rx = x - z @ np.linalg.lstsq(z, x, rcond=None)[0]
    ry = y - z @ np.linalg.lstsq(z, y, rcond=None)[0]
    if rx.std() == 0 or ry.std() == 0:
        return np.nan
    return float(np.corrcoef(rx, ry)[0, 1])


def boot(d, rng, n=N_BOOT):
    pids = sorted(set(d["pid"]))
    by = {p: d[d["pid"] == p] for p in pids}
    vals = []
    for _ in range(n):
        pick = rng.choice(pids, size=len(pids), replace=True)
        v = partial_corr(pd.concat([by[p] for p in pick]))
        if np.isfinite(v):
            vals.append(v)
    return np.array(vals)


def main():
    rng = np.random.default_rng(SEED)
    res, draws = {}, {}
    for tag in ("gpt-4o-mini", "qwen3-8b"):
        df = load(tag)
        if df is None or len(df) < 500:
            print(f"{tag}: not enough data yet")
            continue
        d = pairs_for(df)
        rho = partial_corr(d)
        b = boot(d, rng)
        draws[tag] = b
        lo, hi = np.percentile(b, [2.5, 97.5])
        var_by_round = df.groupby("round")["expressed"].var().to_dict()
        res[tag] = {
            "n_utterances": int(len(df)), "n_pairs": int(len(d)),
            "rho": float(rho), "rho_ci95": [float(lo), float(hi)],
            "variance_by_round": {str(k): float(v) for k, v in var_by_round.items()},
        }
        print(f"{tag:>13s}  rho = {rho:+.4f}  CI [{lo:+.4f}, {hi:+.4f}]  "
              f"(n={len(d)} pairs)")
        print(f"{'':>13s}  expression variance by round: "
              + ", ".join(f"r{k}={v:.0f}" for k, v in sorted(var_by_round.items())))

    if len(draws) == 2:
        a, b = draws["qwen3-8b"], draws["gpt-4o-mini"]
        n = min(len(a), len(b))
        diff = a[:n] - b[:n]
        lo, hi = np.percentile(diff, [2.5, 97.5])
        p = 2 * min((diff <= 0).mean(), (diff >= 0).mean())
        verdict = ("(A) weaker gating propagates more" if lo > 0 else
                   "(C) reversed" if hi < 0 else
                   "(B) not distinguishable")
        res["_contrast"] = {"qwen_minus_gpt": float(np.median(diff)),
                            "ci95": [float(lo), float(hi)],
                            "p_two_sided": float(min(1.0, p)), "verdict": verdict}
        print(f"\nqwen3-8b minus gpt-4o-mini: {np.median(diff):+.4f} "
              f"[{lo:+.4f}, {hi:+.4f}]  p={min(1.0, p):.4f}")
        print(f"registered verdict: {verdict}")

    if res:
        with open(OUT, "w") as fh:
            json.dump(res, fh, indent=2, ensure_ascii=False)
        print(f"\nwritten to {OUT}")


if __name__ == "__main__":
    main()
