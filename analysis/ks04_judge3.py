"""
Third-judge rescoring of the symmetric factorial.

Two judges disagreed about the self-report clause: it is established in three
generators under the first and in none under the second, with a change of sign
for one. With two readers there is no majority to take. This adds a third, from
a family distinct from every generator and from both existing judges, on the
same seed-fixed subsample and with the same prompt and temperature, so that the
three can be counted. Decision rules were frozen before collection in
preregistration/prereg_KS11-12_2026-09-08.md.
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
RAW = os.path.join(HERE, "ks04_judge3_raw.jsonl")
OUT = os.path.join(HERE, "ks04_judge3_result.json")
JUDGE3 = "google/gemini-3.8-flash"
SEED = 42
FRACTION = 0.20
ORDER = ("gpt-4o-mini", "qwen3-8b", "phi-4", "olmo2-7b")


def openrouter(prompt):
    from openai import OpenAI
    client = OpenAI(base_url="https://openrouter.ai/api/v1",
                    api_key=os.environ["OPENROUTER_API_KEY"])
    # This judge reasons before answering, so the token budget has to cover the
    # reasoning as well as the integer; at eight tokens it returns nothing.
    r = client.chat.completions.create(
        model=JUDGE3, messages=[{"role": "user", "content": prompt}],
        temperature=0.0, max_tokens=256)
    text = r.choices[0].message.content
    return text.strip() if text else ""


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
            out.write(json.dumps({"key": key, "judge3_raw": raw,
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
            "judge3_audience_on_ctx": {"change": aud[0], "ci95": [aud[1], aud[2]]},
            "judge3_report_on_felt": {"change": rep[0], "ci95": [rep[1], rep[2]]},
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
