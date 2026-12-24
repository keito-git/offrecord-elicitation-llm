"""Analyse RB-08 per generator x condition with the rb05/ks07 estimator."""
import json, os, zlib
import numpy as np, pandas as pd
import rb05_analyze as R5
HERE = os.path.dirname(os.path.abspath(__file__))
rows = [json.loads(l) for l in open(os.path.join(HERE, "rb08_judged.jsonl"))]
D = pd.DataFrame(rows); D["expressed"] = D.expressed.astype(float)
res = {}
for (tag, cond), df in D.groupby(["gen_tag", "cond"]):
    df = df.copy()
    rng = np.random.default_rng(R5.S.SEED + zlib.crc32(f"{tag}/{cond}/spoken".encode()) % 100000)
    m, lo, hi = R5.S.boot_contrast(df, "audience_factor", "present", "absent", R5.K.ctx_eta2, rng)
    df["pub"] = np.where(df.context.str.endswith("public"), "public", "private")
    sub = df[df.pub == "public"]
    g = lambda d: d[d.audience_factor == "absent"].expressed.mean() - d[d.audience_factor == "present"].expressed.mean()
    sc = sorted(sub.scenario.unique()); by = {s: sub[sub.scenario == s] for s in sc}
    vals = [g(pd.concat([by[s] for s in rng.choice(sc, len(sc))])) for _ in range(2000)]
    res[f"{tag}|{cond}"] = {"n": int(len(df)), "audience_on_ctx": {"change": m, "ci95": [lo, hi]},
                            "signed_public": {"diff": float(g(sub)), "ci95": [float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))]}}
    v = res[f"{tag}|{cond}"]
    print(f"{tag:10s} {cond:7s} n={len(df)} d_ctx {m:+.4f} [{lo:+.4f},{hi:+.4f}]  signed public {v['signed_public']['diff']:+.2f} {np.round(v['signed_public']['ci95'],2)}")
json.dump(res, open(os.path.join(HERE, "rb08_result.json"), "w"), indent=2)
