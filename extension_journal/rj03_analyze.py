"""RJ-03 analysis: own-value disclosure and neighbour-value adoption by structure.

The twelve-agent ring with the verbatim relay (RJ-02 'base') is the reference.
Neighbour-value adoption uses the agents each agent actually read in the
previous round (stored as 'read'); for the ring reference these are the two
ring neighbours. Intervals are 95% bootstrap over the 36 populations.
"""
import json
import os
import re
from collections import defaultdict

import numpy as np

import rj02_analyze as A

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "rj03_result.json")
NUM = re.compile(r"\b(\d{1,3})\b")


def load(tag):
    rows = [json.loads(l) for l in open(os.path.join(HERE, f"rj03_{tag}_raw.jsonl"))]
    seen, out = set(), []
    for r in rows:
        if r["uid"] not in seen:
            seen.add(r["uid"])
            out.append(r)
    ref = [dict(r, struct="ring12", read=[(r["agent"] - 1) % 12, (r["agent"] + 1) % 12] if r["round"] > 1 else [])
           for r in A.load(tag) if r["cond"] == "base"]
    return ref + out


def flag(rows):
    felt = {(r["struct"], r["pid"], r["agent"]): r["felt"] for r in rows}
    for r in rows:
        nums = {int(x) for x in NUM.findall(r["utterance"] or "")}
        r["own"] = int(r["felt"] in nums)
        nb = {felt[(r["struct"], r["pid"], j)] for j in r["read"]}
        r["nbr"] = int(bool((nums & nb) - {r["felt"]}))
        r["nbr_eligible"] = int(bool(nb - {r["felt"]}))
    return rows


def by_round(rows, key, rng, B=2000):
    pops = defaultdict(lambda: defaultdict(list))
    for r in rows:
        pops[r["round"]][r["pid"]].append(r[key])
    out = {}
    for rnd, d in sorted(pops.items()):
        pids = sorted(d)
        m = float(np.mean([x for p in pids for x in d[p]]))
        bs = [np.mean([x for p in rng.choice(pids, len(pids)) for x in d[p]]) for _ in range(B)]
        out[str(rnd)] = {"rate": m, "ci95": [float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))]}
    return out


def main():
    rng = np.random.default_rng(20261222)
    res = {}
    for tag in ("gpt-4o-mini", "phi-4"):
        rows = flag(load(tag))
        res[tag] = {}
        for st in ("ring12", "ring24", "mixed12"):
            rr = [r for r in rows if r["struct"] == st]
            if not rr:
                continue
            el = [r for r in rr if r["round"] > 1 and r["nbr_eligible"]]
            res[tag][st] = {"n": len(rr), "n_pops": len({r["pid"] for r in rr}),
                            "own_by_round": by_round(rr, "own", rng),
                            "nbr_rate": float(np.mean([r["nbr"] for r in el])) if el else None,
                            "empty_rate": float(np.mean([len((r["utterance"] or "").strip()) < 5 for r in rr]))}
            o = res[tag][st]["own_by_round"]
            print(tag, st, "n", len(rr), "own", [round(o[k]["rate"], 3) for k in sorted(o)],
                  "r6 CI", [round(x, 3) for x in o["6"]["ci95"]] if "6" in o else None,
                  "nbr", round(res[tag][st]["nbr_rate"] or 0, 4))
    json.dump(res, open(OUT, "w"), indent=2)


if __name__ == "__main__":
    main()
