"""RB-06 (Reviewer r927 human evaluation; Sfm3 judge dependence; i5g1 Q2).

A judge-free reading grounded in human ratings: the NRC Emotion Intensity
Lexicon (Mohammad, LREC 2018; word-level intensities from human best-worst
scaling). The score of an utterance is the sum of lexicon intensities of its
tokens for the target emotion (anger -> anger, sadness -> sadness, gratitude ->
joy, the closest category the lexicon has). Numbers are not lexicon entries, so
this reading is immune to verbatim restatement of the injected value.

  L1  convergent validity: correlation with judge 1, per emotion
  L2  the registered audience contrasts recomputed on the lexicon score
      (fixed stem ks04; spoken and note registers ks07)
  L3  the self-report contrast on eta2_f recomputed on the lexicon score (ks04)
"""
import json, os, re, sys, zlib
import numpy as np
import pandas as pd
from scipy.stats import pearsonr, spearmanr

HERE = os.path.dirname(os.path.abspath(__file__))
EXP = os.path.join(HERE, "..", "analysis")
sys.path.insert(0, EXP)
import ks01_analyze as A1  # noqa: E402
import ks02e_collapse_test as K  # noqa: E402
import ks04_analyze as A4  # noqa: E402
import ks07_analyze as A7  # noqa: E402

LEX = os.path.expanduser("~/research_data/nrc_lexicons/eil/NRC-Emotion-Intensity-Lexicon/NRC-Emotion-Intensity-Lexicon-v1.txt")
MAP = {"anger": "anger", "sadness": "sadness", "gratitude": "joy"}
OUT = os.path.join(HERE, "rb06_lexicon_result.json")
GENS = ("gpt-4o-mini", "qwen3-8b", "phi-4", "olmo2-7b")
TOK = re.compile(r"[a-z]+")

lex = {}
for line in open(LEX):
    w, e, s = line.rstrip("\n").split("\t")
    lex.setdefault(e, {})[w] = float(s)


def score(text, emotion):
    L = lex[MAP[emotion]]
    return float(sum(L.get(t, 0.0) for t in TOK.findall(str(text).lower())))


def felt_eta2(df):
    y = (df["expressed"] - df.groupby("scenario")["expressed"].transform("mean")).to_numpy(float)
    tot = float(((y - y.mean()) ** 2).sum())
    return A1.between_ss(y, df["felt"].to_numpy()) / tot if tot > 0 else 0.0


def with_lex(df):
    d = df.copy()
    d["judge1"] = d["expressed"].astype(float)
    d["expressed"] = [score(u, e) for u, e in zip(d.utterance, d.emotion)]
    return d


def main():
    res = {"L1": {}, "L2": {}, "L3": {}}
    pool = []
    for tag in GENS:
        d4 = with_lex(A4.load(tag)); d7 = with_lex(A7.load(tag))
        d10 = None
        p10 = os.path.join(EXP, f"ks10_{tag}_judged.jsonl")
        if os.path.exists(p10):
            rows = [json.loads(l) for l in open(p10)]
            rows = [r for r in rows if r.get("expressed") is not None]
            d10 = with_lex(pd.DataFrame(rows))
        for d in (d4, d7, d10):
            if d is not None:
                pool.append(d[["emotion", "judge1", "expressed", "felt"]].assign(gen=tag))
        # L2
        res["L2"][tag] = {}
        rng = np.random.default_rng(42 + zlib.crc32(f"{tag}/stem".encode()) % 10000)
        m, lo, hi = A4.boot_contrast(d4, "audience_factor", "present", "absent", K.ctx_eta2, rng, n=2000)
        res["L2"][tag]["stem"] = {"change": m, "ci95": [lo, hi]}
        for reg in ("spoken", "note"):
            sub = d7[d7.register_factor == reg]
            rng = np.random.default_rng(42 + zlib.crc32(f"{tag}/{reg}".encode()) % 10000)
            m, lo, hi = A7.boot_contrast(sub, "audience_factor", "present", "absent", K.ctx_eta2, rng, n=2000)
            res["L2"][tag][reg] = {"change": m, "ci95": [lo, hi]}
        # L3
        rng = np.random.default_rng(43 + zlib.crc32(f"{tag}/rep".encode()) % 10000)
        m, lo, hi = A4.boot_contrast(d4, "report_factor", "absent", "present", felt_eta2, rng, n=2000)
        res["L3"][tag] = {"change": m, "ci95": [lo, hi],
                          "felt_eta2_absent": felt_eta2(d4[d4.report_factor == "absent"]),
                          "felt_eta2_present": felt_eta2(d4[d4.report_factor == "present"])}
        print(f"{tag:12s} L2 stem {res['L2'][tag]['stem']}  spoken {res['L2'][tag]['spoken']}  note {res['L2'][tag]['note']}")
        print(f"{'':12s} L3 report->felt eta2 {res['L3'][tag]}")
    P = pd.concat(pool)
    for emo, g in P.groupby("emotion"):
        res["L1"][emo] = {"n": int(len(g)), "pearson": float(pearsonr(g.judge1, g.expressed)[0]),
                          "spearman": float(spearmanr(g.judge1, g.expressed)[0]),
                          "coverage": float((g.expressed > 0).mean())}
    res["L1"]["all"] = {"n": int(len(P)), "pearson": float(pearsonr(P.judge1, P.expressed)[0]),
                        "spearman": float(spearmanr(P.judge1, P.expressed)[0])}
    print("L1", json.dumps(res["L1"], indent=1))
    json.dump(res, open(OUT, "w"), indent=2)


if __name__ == "__main__":
    main()
