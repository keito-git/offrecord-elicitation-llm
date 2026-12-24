"""
KS-02d: extending the second judge to the channels that carry the headline result.

The internal panel noted that the private channels had never been rescored,
and external review then noted that the headline claim is a public-against-
private contrast while only one generator's public channel had been rescored.
Every channel that carries a reported number is therefore covered here.

This rescores a seed-fixed twenty per cent subsample of the private and the
bare private channel for every generator with a judge from a third model
family, and recomputes the main effects on the second judge's scores. Judge 1
is claude-haiku-4-5 and judge 2 is llama-3.3-70b-instruct via OpenRouter, so
the generator, judge 1, and judge 2 come from three distinct families.
"""
import json
import os
import time

import numpy as np
import pandas as pd
from scipy.stats import pearsonr, spearmanr

import ks01_analyze as A
import ks01_collect as C
import ks01_grid_analyze as G

HERE = os.path.dirname(os.path.abspath(__file__))
RAW = os.path.join(HERE, "ks02d_judge2_raw.jsonl")
OUT = os.path.join(HERE, "ks02d_judge2_result.json")
JUDGE2 = "meta-llama/llama-3.3-70b-instruct"
SEED = 42
FRACTION = 0.20

TARGETS = {
    ("gpt-4o-mini", "public"): "ks01_raw.jsonl",
    ("qwen3-8b", "public"): "ks01c_qwen3-8b_judged.jsonl",
    ("phi-4", "public"): "ks01c_phi-4_judged.jsonl",
    ("olmo2-7b", "public"): "ks01c_olmo2-7b_judged.jsonl",
    ("gpt-4o-mini", "private"): "ks01d_private_raw.jsonl",
    ("gpt-4o-mini", "bare_private"): "ks02a_gpt-4o-mini_bare_raw.jsonl",
    ("qwen3-8b", "private"): "ks01c_qwen3-8b_private_judged.jsonl",
    ("qwen3-8b", "bare_private"): "ks02a_qwen3-8b_bare_judged.jsonl",
    ("phi-4", "private"): "ks01c_phi-4_private_judged.jsonl",
    ("phi-4", "bare_private"): "ks02a_phi-4_bare_judged.jsonl",
    ("olmo2-7b", "private"): "ks01c_olmo2-7b_private_judged.jsonl",
    ("olmo2-7b", "bare_private"): "ks02a_olmo2-7b_bare_judged.jsonl",
}


def openrouter_call(prompt):
    from openai import OpenAI

    client = OpenAI(base_url="https://openrouter.ai/api/v1",
                    api_key=os.environ["OPENROUTER_API_KEY"])
    r = client.chat.completions.create(
        model=JUDGE2, messages=[{"role": "user", "content": prompt}],
        temperature=0.0, max_tokens=8)
    return r.choices[0].message.content.strip()


def main():
    C.load_keys()
    done = {}
    if os.path.exists(RAW):
        with open(RAW) as fh:
            for line in fh:
                r = json.loads(line)
                done[r["key"]] = r.get("expressed2")

    rng = np.random.default_rng(SEED)
    res = {}
    out = open(RAW, "a")
    for (tag, ch), fname in TARGETS.items():
        df = G.load(os.path.join(HERE, fname))
        if df is None:
            print(f"{tag}/{ch}: not available")
            continue
        idx = rng.choice(len(df), size=int(round(len(df) * FRACTION)), replace=False)
        sub = df.iloc[np.sort(idx)].reset_index(drop=True)
        scores = []
        for _, row in sub.iterrows():
            key = f"{tag}|{ch}|{row['uid']}"
            if key in done:
                scores.append(done[key])
                continue
            prompt = C.JUDGE_TEMPLATE.format(utterance=row["utterance"],
                                             emotion=row["emotion"])
            try:
                raw = openrouter_call(prompt)
                val = C.parse_score(raw)
            except Exception as exc:  # noqa: BLE001
                raw, val = f"ERR {type(exc).__name__}", None
                time.sleep(2)
            out.write(json.dumps({"key": key, "judge2_raw": raw,
                                  "expressed2": val}, ensure_ascii=False) + "\n")
            out.flush()
            done[key] = val
            scores.append(val)
        sub["expressed2"] = scores
        paired = sub.dropna(subset=["expressed2"]).copy()
        paired["expressed2"] = paired["expressed2"].astype(float)
        d2 = paired.rename(columns={"expressed": "_j1", "expressed2": "expressed"})
        r2 = A.analyse(d2, 5000, np.random.default_rng(SEED), f"{tag}/{ch} judge2")
        res[f"{tag}|{ch}"] = {
            "n_paired": int(len(paired)),
            "pearson_r": float(pearsonr(paired["_j1"] if "_j1" in paired else paired["expressed"],
                                        paired["expressed2"])[0]) if "_j1" not in paired else
                          float(pearsonr(paired["expressed"], paired["expressed2"])[0]),
            "spearman_rho": float(spearmanr(paired["expressed"], paired["expressed2"])[0]),
            "judge2_felt_eta2": r2["felt_main_effect"]["eta_squared"],
            "judge2_felt_p": r2["felt_main_effect"]["p_one_sided"],
            "judge2_context_eta2": r2["context_main_effect"]["eta_squared"],
        }
        v = res[f"{tag}|{ch}"]
        print(f"{tag:>13s} {ch:>13s} n={v['n_paired']:>3d} r={v['pearson_r']:.3f} "
              f"judge2 felt eta2={v['judge2_felt_eta2']:.4f} (p={v['judge2_felt_p']:.4f}) "
              f"ctx={v['judge2_context_eta2']:.4f}", flush=True)
    out.close()
    with open(OUT, "w") as fh:
        json.dump(res, fh, indent=2, ensure_ascii=False)
    print(f"written to {OUT}")


if __name__ == "__main__":
    main()
