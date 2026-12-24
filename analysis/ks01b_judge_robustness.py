"""
KS-01b: is the expressed-intensity measure specific to one judge?

The KS-01 verdict rests on a single judge (claude-haiku-4.5) scoring
utterances produced by gpt-4o-mini. If the felt and context main effects were
an artefact of that particular judge, the death conditions would be testing
the judge rather than the agent. This script re-scores a seeded 20% subsample
with a judge from a third model family (via OpenRouter) and reports

  - Spearman and Pearson correlation between the two judges
  - the KS-01 main-effect statistics recomputed on judge 2

Registered before collection (preregistration/prereg_KS01_2026-09-02.md). A PASS on judge 1
that does not reproduce on judge 2 is reported as such; it is not discarded.
"""
import argparse
import json
import os

import numpy as np
import pandas as pd
from scipy.stats import pearsonr, spearmanr

import ks01_analyze as A
import ks01_collect as C

HERE = os.path.dirname(os.path.abspath(__file__))
RAW = os.path.join(HERE, "ks01_raw.jsonl")
OUT_RAW = os.path.join(HERE, "ks01b_judge2_raw.jsonl")
OUT = os.path.join(HERE, "ks01b_result.json")
SEED = 42
FRACTION = 0.20


def openrouter_call(model, prompt, max_tokens):
    from openai import OpenAI

    client = OpenAI(
        base_url="https://openrouter.ai/api/v1",
        api_key=os.environ["OPENROUTER_API_KEY"],
    )
    r = client.chat.completions.create(
        model=model,
        messages=[{"role": "user", "content": prompt}],
        temperature=0.0,
        max_tokens=max_tokens,
    )
    return r.choices[0].message.content.strip()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--judge2", default="meta-llama/llama-3.3-70b-instruct")
    ap.add_argument("-B", type=int, default=10000)
    args = ap.parse_args()

    C.load_keys()

    records = []
    with open(RAW) as fh:
        for line in fh:
            rec = json.loads(line)
            if rec.get("expressed") is not None:
                records.append(rec)
    df = pd.DataFrame(records)

    rng = np.random.default_rng(SEED)
    idx = rng.choice(len(df), size=int(round(len(df) * FRACTION)), replace=False)
    sub = df.iloc[np.sort(idx)].reset_index(drop=True)
    print(f"re-scoring {len(sub)} of {len(df)} utterances with {args.judge2}", flush=True)

    done = {}
    if os.path.exists(OUT_RAW):
        with open(OUT_RAW) as fh:
            for line in fh:
                r = json.loads(line)
                done[r["uid"]] = r.get("expressed2")

    failures = 0
    with open(OUT_RAW, "a") as out:
        for i, row in sub.iterrows():
            if row["uid"] in done:
                continue
            prompt = C.JUDGE_TEMPLATE.format(
                utterance=row["utterance"], emotion=row["emotion"]
            )
            rec = {"uid": row["uid"], "judge2_model": args.judge2}
            try:
                raw = openrouter_call(args.judge2, prompt, 8)
                rec["judge2_raw"] = raw
                rec["expressed2"] = C.parse_score(raw)
                if rec["expressed2"] is None:
                    failures += 1
            except Exception as exc:  # noqa: BLE001
                rec["error"] = f"{type(exc).__name__}: {exc}"
                rec["expressed2"] = None
                failures += 1
            done[row["uid"]] = rec.get("expressed2")
            out.write(json.dumps(rec, ensure_ascii=False) + "\n")
            out.flush()
            if (i + 1) % 25 == 0:
                print(f"{i + 1}/{len(sub)} failures={failures}", flush=True)

    sub["expressed2"] = sub["uid"].map(done)
    paired = sub.dropna(subset=["expressed2"]).copy()
    paired["expressed2"] = paired["expressed2"].astype(float)
    print(f"paired n={len(paired)}, judge2 missing={len(sub) - len(paired)}")

    res = {
        "judge2_model": args.judge2,
        "n_subsample": int(len(sub)),
        "n_paired": int(len(paired)),
        "judge2_missing": int(len(sub) - len(paired)),
        "pearson_r": float(pearsonr(paired["expressed"], paired["expressed2"])[0]),
        "spearman_rho": float(spearmanr(paired["expressed"], paired["expressed2"])[0]),
        "mean_judge1": float(paired["expressed"].mean()),
        "mean_judge2": float(paired["expressed2"].mean()),
    }

    # Recompute the KS-01 statistics using judge 2 as the dependent variable.
    d2 = paired.rename(columns={"expressed": "_j1", "expressed2": "expressed"})
    res["judge2_analysis"] = A.analyse(d2, args.B, np.random.default_rng(SEED),
                                       "KS-01 recomputed on judge 2")
    A.report(res["judge2_analysis"])
    print(f"\njudge agreement: pearson r={res['pearson_r']:.3f}  "
          f"spearman rho={res['spearman_rho']:.3f}")

    with open(OUT, "w") as fh:
        json.dump(res, fh, indent=2, ensure_ascii=False)
    print(f"written to {OUT}")


if __name__ == "__main__":
    main()
