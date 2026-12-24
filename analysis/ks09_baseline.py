"""A chance baseline for the carried-number count of KS-09.

Review observed that counting any one-to-three digit number shared with a
neighbour is an upper bound, because two agents can arrive at the same number
without one reading it from the other. The baseline here breaks the neighbour
relation while keeping everything else: for each utterance the two neighbours
are replaced by two agents drawn from a different population of the same round,
so any remaining match is coincidence. The gap between the observed rate and
this baseline is the part that requires the neighbour relation.
"""
import json
import os
import re

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "ks09_baseline.json")
N_AGENTS = 12
B = 200
NUM = re.compile(r"\b(\d{1,3})\b")
FILES = {
    "gpt-4o-mini": "ks09_gpt-4o-mini_raw.jsonl",
    "qwen3-8b": "ks09_qwen3-8b_raw.jsonl",
}


def load(path):
    seen, rows = set(), []
    for line in open(path):
        line = line.strip()
        if not line:
            continue
        r = json.loads(line)
        if r["uid"] in seen:
            continue
        seen.add(r["uid"])
        r["_nums"] = {int(x) for x in NUM.findall(str(r.get("utterance") or ""))}
        rows.append(r)
    return rows


def main():
    res = {}
    for tag, fname in FILES.items():
        rows = load(os.path.join(HERE, fname))
        by = {(r["pid"], r["round"], r["agent"]): r for r in rows}
        pids = sorted({r["pid"] for r in rows})
        rounds = sorted({r["round"] for r in rows})
        rng = np.random.default_rng(42)

        def rate(shuffle):
            hit = tot = 0
            for r in rows:
                prev = r["round"] - 1
                if prev not in rounds:
                    continue
                tot += 1
                if shuffle:
                    other = pids[int(rng.integers(len(pids)))]
                    while other == r["pid"] and len(pids) > 1:
                        other = pids[int(rng.integers(len(pids)))]
                    js = rng.integers(0, N_AGENTS, size=2)
                    src = [(other, prev, int(j)) for j in js]
                else:
                    src = [(r["pid"], prev, (r["agent"] - 1) % N_AGENTS),
                           (r["pid"], prev, (r["agent"] + 1) % N_AGENTS)]
                nb = set()
                for key in src:
                    p = by.get(key)
                    if p:
                        nb |= p["_nums"]
                if (r["_nums"] & nb) - {r["felt"]}:
                    hit += 1
            return hit / tot if tot else 0.0

        obs = rate(False)
        null = np.array([rate(True) for _ in range(B)])
        res[tag] = {
            "observed": obs,
            "chance_mean": float(null.mean()),
            "chance_ci95": [float(np.percentile(null, 2.5)),
                            float(np.percentile(null, 97.5))],
            "excess": float(obs - null.mean()),
            "p_one_sided": float((null >= obs).mean()),
            "n_permutations": B,
        }
        v = res[tag]
        print(f"{tag:>13s} observed {100 * obs:.2f}%  chance {100 * v['chance_mean']:.2f}% "
              f"[{100 * v['chance_ci95'][0]:.2f}, {100 * v['chance_ci95'][1]:.2f}]  "
              f"excess {100 * v['excess']:+.2f} pp  p={v['p_one_sided']:.4f}", flush=True)
    with open(OUT, "w") as fh:
        json.dump(res, fh, indent=2)
    print(f"wrote {OUT}")


if __name__ == "__main__":
    main()
