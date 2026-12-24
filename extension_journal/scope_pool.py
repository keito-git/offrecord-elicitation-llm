"""Random-effects (DerSimonian-Laird) pooling of the 29 spoken-register scope conditions.

Standard errors are recovered from the 95% bootstrap intervals (width / 3.92).
Conditions share generators and scenarios, so the pooled interval is an
approximate summary rather than an exact test.
"""
import json
import os

import numpy as np

import make_fig_scope as M

HERE = os.path.dirname(os.path.abspath(__file__))


def pool(vals):
    e = np.array([v[0] for v in vals])
    se = np.array([(v[1][1] - v[1][0]) / 3.92 for v in vals])
    w = 1 / se ** 2
    m = (w * e).sum() / w.sum()
    q = (w * (e - m) ** 2).sum()
    k = len(e)
    tau2 = max(0.0, (q - (k - 1)) / (w.sum() - (w ** 2).sum() / w.sum()))
    ws = 1 / (se ** 2 + tau2)
    mr = (ws * e).sum() / ws.sum()
    sr = 1 / np.sqrt(ws.sum())
    return {"k": k, "estimate": float(mr), "ci95": [float(mr - 1.96 * sr), float(mr + 1.96 * sr)],
            "tau2": float(tau2)}


rs = M.rows()
res = {"ctx": pool([(r[2], r[3]) for r in rs]),
       "signed_public": pool([(r[4], r[5]) for r in rs if r[4] is not None])}
json.dump(res, open(os.path.join(HERE, "scope_pool.json"), "w"), indent=2)
print(json.dumps(res, indent=1))
