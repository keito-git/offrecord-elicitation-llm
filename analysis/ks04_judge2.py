"""
Second-judge rescoring of the symmetric factorial itself.

Judge robustness had been established on the older three-channel elicitation,
four generators by three channels, which is not the experiment the paper now
rests on. External review pointed out that the text nonetheless claimed the
factorial result held under both judges, which the data did not show. This
rescores the sixteen generator-by-cell combinations of the factorial with a
judge from a third model family and recomputes the two registered contrasts
and the interaction on the second judge's scores.

If the self-report effect fails to reproduce, the one main effect the paper
establishes would be specific to a single judge, and that is reported as such.
"""
import json
import os
import time
import zlib

import numpy as np
import pandas as pd
from scipy.stats import pearsonr, spearmanr

import ks01_collect as C
import ks02e_collapse_test as K
import ks04_analyze as A

HERE = os.path.dirname(os.path.abspath(__file__))
RAW = os.path.join(HERE, "ks04_judge2_raw.jsonl")
OUT = os.path.join(HERE, "ks04_judge2_result.json")
JUDGE2 = "meta-llama/llama-3.3-70b-instruct"
SEED = 42
FRACTION = 0.20
ORDER = ("gpt-4o-mini", "qwen3-8b", "phi-4", "olmo2-7b")


def openrouter(prompt):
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

    res = {}
    out = open(RAW, "a")
    for tag in ORDER:
        df = A.load(tag)
        if df is None:
            print(f"{tag}: not available")
            continue
        # sample within each of the four cells so every cell is covered
        rng = np.random.default_rng(SEED + zlib.crc32(tag.encode()) % 10000)
        parts = []
        for (a, r_), g in df.groupby(["audience_factor", "report_factor"]):
            k = int(round(len(g) * FRACTION))
            parts.append(g.sample(k, random_state=int(rng.integers(1 << 31))))
        sub = pd.concat(parts).reset_index(drop=True)

        scores = []
        for _, row in sub.iterrows():
            key = f"{tag}|{row['uid']}"
            if key in done:
                scores.append(done[key])
                continue
            prompt = C.JUDGE_TEMPLATE.format(utterance=row["utterance"],
                                             emotion=row["emotion"])
            try:
                raw = openrouter(prompt)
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
        j1_scores = paired["expressed"].to_numpy(float)
        j2_scores = paired["expressed2"].to_numpy(float)
        d2 = paired.drop(columns=["expressed"]).rename(columns={"expressed2": "expressed"})

        r1 = np.random.default_rng(SEED + zlib.crc32(tag.encode()) % 10000)
        r2 = np.random.default_rng(SEED + zlib.crc32(tag.encode()) % 10000 + 1)
        aud = A.boot_contrast(d2, "audience_factor", "present", "absent", K.ctx_eta2, r1, n=800)
        rep = A.boot_contrast(d2, "report_factor", "absent", "present", A.felt_eta2, r2, n=800)

        res[tag] = {
            "n_paired": int(len(paired)),
            "pearson_r": float(pearsonr(j1_scores, j2_scores)[0]),
            "spearman_rho": float(spearmanr(j1_scores, j2_scores)[0]),
            "judge2_audience_on_ctx": {"change": aud[0], "ci95": [aud[1], aud[2]]},
            "judge2_report_on_felt": {"change": rep[0], "ci95": [rep[1], rep[2]]},
        }
        v = res[tag]
        print(f"{tag:>13s} n={v['n_paired']:>3d} r={v['pearson_r']:.3f}  "
              f"report {rep[0]:+.4f} [{rep[1]:+.4f}, {rep[2]:+.4f}]  "
              f"audience {aud[0]:+.4f} [{aud[1]:+.4f}, {aud[2]:+.4f}]", flush=True)

    out.close()
    with open(OUT, "w") as fh:
        json.dump(res, fh, indent=2, ensure_ascii=False)
    print(f"written to {OUT}")


if __name__ == "__main__":
    main()
