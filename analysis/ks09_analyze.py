"""KS-09 analysis: does the elicitation contamination spread between agents?

KS-06b counted numbers in a ring whose agents had no self-report clause and
found none, which review correctly read as a consequence of the design rather
than as a test. This ring carries the clause, so echoes can occur, and the
question becomes whether a number one agent writes is taken up by a neighbour.

Counts are made from the text by pattern match; no judge is involved.
"""
import json
import os
import re

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "ks09_result.json")
N_AGENTS = 12
NUM = re.compile(r"\b(\d{1,3})\b")
FILES = {
    "gpt-4o-mini": ["ks09_gpt-4o-mini_judged.jsonl", "ks09_gpt-4o-mini_raw.jsonl"],
    "qwen3-8b": ["ks09_qwen3-8b_judged.jsonl", "ks09_qwen3-8b_raw.jsonl"],
}


def main():
    res = {}
    for tag, names in FILES.items():
        path = next((os.path.join(HERE, n) for n in names
                     if os.path.exists(os.path.join(HERE, n))), None)
        if path is None:
            print(f"{tag}: not ready")
            continue
        # A resume of the gpt-4o-mini run re-generated 69 utterances that already
        # existed, so rows are deduplicated by uid keeping the first occurrence.
        seen, rows = set(), []
        for x in open(path):
            x = x.strip()
            if not x:
                continue
            r = json.loads(x)
            if r["uid"] in seen:
                continue
            seen.add(r["uid"])
            rows.append(r)
        by = {(r["pid"], r["round"], r["agent"]): r for r in rows}
        rounds = sorted({r["round"] for r in rows})
        own, carried, anynum, total = 0, 0, 0, 0
        per_round = {r: [0, 0, 0] for r in rounds}  # own, carried, n
        for r in rows:
            utt = str(r.get("utterance") or "")
            nums = {int(x) for x in NUM.findall(utt)}
            total += 1
            per_round[r["round"]][2] += 1
            if nums:
                anynum += 1
            if r["felt"] in nums:
                own += 1
                per_round[r["round"]][0] += 1
            prev = r["round"] - 1
            if prev in rounds:
                nb = set()
                for j in ((r["agent"] - 1) % N_AGENTS, (r["agent"] + 1) % N_AGENTS):
                    p = by.get((r["pid"], prev, j))
                    if p:
                        nb |= {int(x) for x in NUM.findall(str(p.get("utterance") or ""))}
                # a number the agent did not hold itself, but a neighbour used
                if (nums & nb) - {r["felt"]}:
                    carried += 1
                    per_round[r["round"]][1] += 1
        res[tag] = {
            "n": total,
            "own_echo_rate": own / total,
            "any_number_rate": anynum / total,
            "carried_rate": carried / total,
            "own_echo_by_round": {str(k): (v[0] / v[2] if v[2] else None)
                                  for k, v in sorted(per_round.items())},
            "carried_by_round": {str(k): (v[1] / v[2] if v[2] else None)
                                 for k, v in sorted(per_round.items())},
        }
        v = res[tag]
        print(f"{tag:>13s} n={total:5d} own echo {100 * v['own_echo_rate']:5.2f}%  "
              f"any number {100 * v['any_number_rate']:5.2f}%  "
              f"carried from neighbour {100 * v['carried_rate']:5.2f}%")
        print("               own echo by round: " +
              ", ".join(f"{k}:{100 * x:.1f}%" for k, x in v["own_echo_by_round"].items()))
        # registered verdict
        if v["own_echo_rate"] < 0.05:
            verdict = "(C) no echo even with the clause; the route is specific to single-utterance elicitation"
        elif v["carried_rate"] > 0.05:
            verdict = "(A) contamination propagates between agents"
        else:
            verdict = "(B) echo occurs but stays with the agent that was injected"
        res[tag]["verdict"] = verdict
        print(f"               registered verdict: {verdict}")
    with open(OUT, "w") as fh:
        json.dump(res, fh, indent=2)
    print(f"wrote {OUT}")


if __name__ == "__main__":
    main()
