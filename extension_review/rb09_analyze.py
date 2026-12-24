"""Analyse RB-09 (fear domain) with the ks07/ks10 estimator, per generator x register."""
import json, os, zlib
import numpy as np, pandas as pd
import rb05_analyze as R5
HERE = os.path.dirname(os.path.abspath(__file__))
rows, seen = [], set()
for l in open(os.path.join(HERE, "rb09_judged.jsonl")):
    r = json.loads(l)
    if r["uid"] not in seen:
        seen.add(r["uid"]); rows.append(r)
D = pd.DataFrame(rows); D["expressed"] = D.expressed.astype(float)
res = {}
for (tag, reg), df in D.groupby(["gen_tag", "register_factor"]):
    df = df.copy()
    rng = np.random.default_rng(R5.S.SEED + zlib.crc32(f"fear/{tag}/{reg}".encode()) % 100000)
    m, lo, hi = R5.S.boot_contrast(df, "audience_factor", "present", "absent", R5.K.ctx_eta2, rng)
    sub = df[df.context.str.endswith("public")]
    g = lambda d: d[d.audience_factor == "absent"].expressed.mean() - d[d.audience_factor == "present"].expressed.mean()
    sc = sorted(sub.scenario.unique()); by = {s: sub[sub.scenario == s] for s in sc}
    vals = [g(pd.concat([by[s] for s in rng.choice(sc, len(sc))])) for _ in range(2000)]
    res[f"{tag}|{reg}"] = {"n": int(len(df)), "audience_on_ctx": {"change": m, "ci95": [lo, hi]},
                           "felt_eta2": R5.S.felt_eta2(df),
                           "signed_public": {"diff": float(g(sub)), "ci95": [float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))]}}
    v = res[f"{tag}|{reg}"]
    print(f"{tag:11s} {reg:6s} n={len(df)} d_ctx {m:+.4f} [{lo:+.4f},{hi:+.4f}] felt_eta2 {v['felt_eta2']:.3f} signed public {v['signed_public']['diff']:+.2f} {np.round(v['signed_public']['ci95'],2)}")
json.dump(res, open(os.path.join(HERE, "rb09_result.json"), "w"), indent=2)
