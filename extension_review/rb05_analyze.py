"""Analyse RB-05 with the estimator of ks07 (scenario bootstrap, 3,000 draws)."""
import json, os, sys, zlib
import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "analysis"))
import ks07_analyze as S  # noqa: E402
import ks02e_collapse_test as K  # noqa: E402
import rb02_audience_publicity as P  # noqa: E402

OUT = os.path.join(HERE, "rb05_result.json")


def load(cond):
    rows, seen = [], set()
    for l in open(os.path.join(HERE, f"rb05_{cond}_judged.jsonl")):
        r = json.loads(l)
        if r.get("expressed") is None or r["uid"] in seen or len(r["utterance"].strip()) < 5:
            continue
        seen.add(r["uid"]); rows.append(r)
    d = pd.DataFrame(rows); d["expressed"] = d.expressed.astype(float)
    return d


def main():
    res = {}
    conds = [c for c in ("para1", "para2", "temp07", "gpt-4o", "gpt-4.1", "deepseek-v3.2", "qwen3-235b", "mistral-large")
             if os.path.exists(os.path.join(HERE, f"rb05_{c}_judged.jsonl"))]
    for cond in conds:
        df = load(cond)
        rng = np.random.default_rng(S.SEED + zlib.crc32(f"{cond}/spoken".encode()) % 100000)
        m, lo, hi = S.boot_contrast(df, "audience_factor", "present", "absent", K.ctx_eta2, rng)
        pres = K.ctx_eta2(df[df.audience_factor == "present"]); absn = K.ctx_eta2(df[df.audience_factor == "absent"])
        df["pub"] = np.where(df.context.str.endswith("public"), "public", "private")
        sg = {}
        for pv in ("public", "private"):
            sub = df[df.pub == pv]
            g = lambda d: d[d.audience_factor == "absent"].expressed.mean() - d[d.audience_factor == "present"].expressed.mean()
            sc = sorted(sub.scenario.unique()); by = {s: sub[sub.scenario == s] for s in sc}
            vals = [g(pd.concat([by[s] for s in rng.choice(sc, len(sc))])) for _ in range(2000)]
            sg[pv] = {"diff": float(g(sub)), "ci95": P.ci(vals)}
        felt = S.felt_eta2(df)
        res[cond] = {"n": int(len(df)), "ctx_eta2_present": pres, "ctx_eta2_absent": absn,
                     "audience_on_ctx": {"change": m, "ci95": [lo, hi]}, "signed": sg, "felt_eta2": felt}
        print(f"{cond:8s} n={len(df)} ctx eta2 {pres:.4f}->{absn:.4f} change {m:+.4f} [{lo:+.4f},{hi:+.4f}] "
              f"| signed public {sg['public']['diff']:+.2f} {sg['public']['ci95']} private {sg['private']['diff']:+.2f} | felt eta2 {felt:.3f}")
    json.dump(res, open(OUT, "w"), indent=2)


if __name__ == "__main__":
    main()
