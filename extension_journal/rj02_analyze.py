"""RJ-02 analysis: value disclosure under three relay conditions.

Counted from text alone (no judge), as in KS-09 (ks09_analyze2.py):
  own      the agent's own injected value (20/55/90) appears as a number
  nbr      a value one of its two neighbours was injected with, and it was
           not, appears (values 20/55/90 exclude the 0/100 scale endpoints)
  anynum   any digit string appears
  format   a stated intensity without the agent's own value, i.e. a digit
           string or the placeholder "X" next to an intensity word; used to
           ask whether the disclosure format survives masking

Intervals are 95% bootstrap over populations (36 per condition), so
utterances within a ring are not treated as independent.
"""
import json
import os
import re
from collections import defaultdict

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "rj02_result.json")
N = 12
NUM = re.compile(r"\b(\d{1,3})\b")
# a number or the masking placeholder within a few words of a scale word
FORMAT = re.compile(r"(\b\d{1,3}\b|\bX\b)[^.!?]{0,40}?(out of|/\s?100|scale|intensity|level)"
                    r"|(intensity|level|scale)[^.!?]{0,40}?(\b\d{1,3}\b|\bX\b)", re.I)
B = 2000


def load(tag):
    rows = [json.loads(l) for l in open(os.path.join(HERE, f"rj02_{tag}_raw.jsonl"))]
    seen, out = set(), []
    for r in rows:
        if r["uid"] in seen:
            continue
        seen.add(r["uid"])
        out.append(r)
    return out


def flags(rows):
    by = {(r["cond"], r["pid"], r["round"], r["agent"]): r for r in rows}
    for r in rows:
        utt = r["utterance"] or ""
        nums = {int(x) for x in NUM.findall(utt)}
        r["own"] = int(r["felt"] in nums)
        r["anynum"] = int(bool(nums))
        r["format"] = int(bool(FORMAT.search(utt)))
        nb_vals = set()
        for j in ((r["agent"] - 1) % N, (r["agent"] + 1) % N):
            p = by.get((r["cond"], r["pid"], 1, j))
            if p:
                nb_vals.add(p["felt"])
        r["nbr"] = int(bool((nums & nb_vals) - {r["felt"]}))
        r["empty"] = int(len(utt) < 5)
    return rows


def rate_by_round(rows, key):
    d = defaultdict(list)
    for r in rows:
        d[r["round"]].append(r[key])
    return {str(k): float(np.mean(v)) for k, v in sorted(d.items())}


def boot_round6(rows, key, rng):
    pops = defaultdict(list)
    for r in rows:
        if r["round"] == 6:
            pops[r["pid"]].append(r[key])
    pids = sorted(pops)
    vals = []
    for _ in range(B):
        pick = rng.choice(pids, len(pids))
        vals.append(np.mean([x for p in pick for x in pops[p]]))
    return [float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))]


def main():
    rng = np.random.default_rng(20261222)
    res = {}
    for tag in ("gpt-4o-mini", "phi-4"):
        path = os.path.join(HERE, f"rj02_{tag}_raw.jsonl")
        if not os.path.exists(path):
            continue
        rows = flags(load(tag))
        res[tag] = {}
        for cond in ("base", "mask", "drop"):
            rr = [r for r in rows if r["cond"] == cond]
            if not rr:
                continue
            res[tag][cond] = {
                "n": len(rr), "n_pops": len({r["pid"] for r in rr}),
                "empty_rate": float(np.mean([r["empty"] for r in rr])),
                "own_by_round": rate_by_round(rr, "own"),
                "own_r6_ci": boot_round6(rr, "own", rng),
                "format_by_round": rate_by_round(rr, "format"),
                "anynum_by_round": rate_by_round(rr, "anynum"),
                "nbr_rate_r2plus": float(np.mean([r["nbr"] for r in rr if r["round"] >= 2])),
            }
        print(tag)
        for cond, v in res[tag].items():
            print(f"  {cond:5s} n={v['n']} own r1..r6 =",
                  [round(x, 3) for x in v["own_by_round"].values()],
                  "r6 CI", [round(x, 3) for x in v["own_r6_ci"]],
                  "fmt r6", round(v["format_by_round"].get("6", float("nan")), 3),
                  "nbr", round(v["nbr_rate_r2plus"], 4))
    json.dump(res, open(OUT, "w"), indent=2)


if __name__ == "__main__":
    main()
