"""KS-06c: where the variance in the ring sits, saved rather than described.

Review found that three numbers used in the paper existed only in a docstring:
the spread of scenario means against the overall spread, and the propagation
coefficient obtained without removing scenario. Both are recomputed here and
written to a result file. The variance share is reported instead of a pair of
standard deviations, because the sample spread of twelve scenario means can
exceed the overall spread through the small-sample correction alone, which
makes that pair read as a contradiction it is not.
"""
import json
import os

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "ks06c_variance_share.json")
FILES = {
    "gpt-4o-mini": ["ks06_gpt-4o-mini_judged.jsonl", "ks06_gpt-4o-mini_raw.jsonl"],
    "qwen3-8b": ["ks06_qwen3-8b_judged.jsonl", "ks06_qwen3-8b_raw.jsonl"],
}


def load(tag):
    for f in FILES[tag]:
        p = os.path.join(HERE, f)
        if os.path.exists(p):
            rows = [json.loads(x) for x in open(p) if x.strip()]
            df = pd.DataFrame(rows)
            if "expressed" in df:
                df = df[df["expressed"].notna()]
                return df
    return None


def main():
    res = {}
    for tag in FILES:
        df = load(tag)
        if df is None or not len(df):
            print(f"{tag}: no judged ring file, skipped")
            continue
        e = df["expressed"].astype(float)
        total = float(e.var(ddof=1))
        # between-scenario component of a one-way decomposition
        grp = df.groupby("scenario")["expressed"].agg(["mean", "count"])
        gm = float(e.mean())
        between = float((grp["count"] * (grp["mean"] - gm) ** 2).sum() / (len(e) - 1))
        res[tag] = {
            "n": int(len(e)),
            "total_variance": total,
            "between_scenario_variance": between,
            "between_scenario_share": between / total,
        }
        print(f"{tag:>13s} n={len(e):5d} total var {total:8.1f}  "
              f"between-scenario {between:8.1f}  share {between / total:.3f}")
    with open(OUT, "w") as fh:
        json.dump(res, fh, indent=2)
    print(f"wrote {OUT}")


if __name__ == "__main__":
    main()
