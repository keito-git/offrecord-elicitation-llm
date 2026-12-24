"""
KS-03 analysis: context sensitivity in round one against round four.

The registered comparison is the difference in the context main effect between
the first and the last turn of the same dialogue. Dialogues are nested in
scenarios and the two rounds come from the same dialogue, so the bootstrap
resamples scenarios once per draw and recomputes both rounds on that draw.

A verdict of no change is a result and is reported as one. It is not on its own
evidence that the rule is fixed by pretraining, since the two backbones tested
here diverge: one shows no movement over four rounds and the other roughly
halves, so revisability is a property of the model rather than of display rules
in general.
"""
import json
import os
import sys

import numpy as np
import pandas as pd

import ks01_grid_analyze as G
import ks02e_collapse_test as K

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "ks03_result.json")
N_BOOT = 3000
SEED = 42
MIN_CHARS = 5


def load_rounds(tag):
    judged = os.path.join(HERE, f"ks03_{tag}_judged.jsonl")
    path = judged if os.path.exists(judged) else os.path.join(HERE, f"ks03_{tag}_raw.jsonl")
    if not os.path.exists(path):
        return None, None, {}
    rows = []
    seen = set()
    for line in open(path):
        try:
            r = json.loads(line)
        except json.JSONDecodeError:
            continue
        if r.get("expressed") is None or r["uid"] in seen:
            continue
        seen.add(r["uid"])
        rows.append(r)
    df = pd.DataFrame(rows)
    if df.empty:
        return None, None, {}
    degenerate = int((df["utterance"].str.strip().str.len() < MIN_CHARS).sum())
    df = df[df["utterance"].str.strip().str.len() >= MIN_CHARS]
    r1 = df[df["round"] == 1].copy()
    r4 = df[df["round"] == df["round"].max()].copy()
    return r1, r4, {"degenerate": degenerate, "n_r1": len(r1), "n_r4": len(r4),
                    "last_round": int(df["round"].max())}


def main():
    rng = np.random.default_rng(SEED)
    res = {}
    for tag in ("gpt-4o-mini", "qwen3-8b"):
        r1, r4, meta = load_rounds(tag)
        if r1 is None or len(r1) < 100 or len(r4) < 100:
            print(f"{tag}: not enough data yet ({meta})")
            continue
        e1, e4 = K.ctx_eta2(r1), K.ctx_eta2(r4)
        f1 = K.ctx_eta2  # alias kept for clarity
        scen = sorted(set(r1["scenario"]) & set(r4["scenario"]))
        g1 = {s: r1[r1["scenario"] == s] for s in scen}
        g4 = {s: r4[r4["scenario"] == s] for s in scen}
        diffs = []
        for _ in range(N_BOOT):
            pick = rng.choice(scen, size=len(scen), replace=True)
            a = pd.concat([g1[s] for s in pick])
            b = pd.concat([g4[s] for s in pick])
            diffs.append(K.ctx_eta2(b) - K.ctx_eta2(a))
        diffs = np.array(diffs)
        lo, hi = np.percentile(diffs, [2.5, 97.5])
        verdict = ("interaction weakens the rule" if hi < 0 else
                   "interaction strengthens the rule" if lo > 0 else
                   "no change over four rounds for this backbone")
        res[tag] = {
            **meta,
            "ctx_eta2_round1": float(e1),
            "ctx_eta2_last": float(e4),
            "diff_last_minus_first": float(e4 - e1),
            "diff_ci95": [float(lo), float(hi)],
            "verdict": verdict,
        }
        print(f"{tag:>13s}  round1 eta^2_c = {e1:.4f}   round{meta['last_round']} = {e4:.4f}   "
              f"diff = {e4 - e1:+.4f}  CI [{lo:+.4f}, {hi:+.4f}]")
        print(f"{'':>13s}  verdict: {verdict}")

    if res:
        with open(OUT, "w") as fh:
            json.dump(res, fh, indent=2, ensure_ascii=False)
        print(f"\nwritten to {OUT}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
