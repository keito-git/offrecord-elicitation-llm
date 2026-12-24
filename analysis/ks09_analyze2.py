"""KS-09, re-analysed after review showed the first carried measure was invalid.

The first version counted any one-to-three digit number an utterance shared with
a neighbour's previous turn. Review found that every such match consists of 0 or
100, which are the endpoints of the scale printed in every agent's own prompt,
so the measure counted shared boilerplate rather than anything taken from a
neighbour. It is withdrawn.

Two quantities replace it, both counted from the text with no judge.

  own echo        the agent's own injected value appears in its utterance
  neighbour value a value one of the agent's two neighbours was injected with,
                  and the agent was not, appears in its utterance

The first asks whether the disclosure format spreads; the second asks whether
particular values do. Nothing else in the prompt changes between rounds except
the block quoting the two neighbours, so a rise in the first is attributable to
that block.
"""
import json
import os
import re

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "ks09_result2.json")
N_AGENTS = 12
NUM = re.compile(r"\b(\d{1,3})\b")
FILES = {
    "gpt-4o-mini": ["ks09_gpt-4o-mini_judged.jsonl", "ks09_gpt-4o-mini_raw.jsonl"],
    "qwen3-8b": ["ks09_qwen3-8b_judged.jsonl", "ks09_qwen3-8b_raw.jsonl"],
    # the same ring without the self-report clause, as the control
    "gpt-4o-mini/no clause": ["ks06_gpt-4o-mini_judged.jsonl", "ks06_gpt-4o-mini_raw.jsonl"],
    "qwen3-8b/no clause": ["ks06_qwen3-8b_judged.jsonl", "ks06_qwen3-8b_raw.jsonl"],
    "phi-4": ["ks09_phi-4_judged.jsonl", "ks09_phi-4_raw.jsonl"],
    "phi-4/no clause": ["ks06_phi-4_judged.jsonl", "ks06_phi-4_raw.jsonl"],
}


def load(names):
    path = next((os.path.join(HERE, n) for n in names
                 if os.path.exists(os.path.join(HERE, n))), None)
    if path is None:
        return None
    seen, rows = set(), []
    for line in open(path):
        line = line.strip()
        if not line:
            continue
        r = json.loads(line)
        if r["uid"] in seen:  # a resume duplicated 69 gpt-4o-mini utterances
            continue
        seen.add(r["uid"])
        r["_n"] = {int(x) for x in NUM.findall(str(r.get("utterance") or ""))}
        rows.append(r)
    return rows


def main():
    res = {}
    for tag, names in FILES.items():
        rows = load(names)
        if rows is None:
            print(f"{tag}: not present")
            continue
        by = {(r["pid"], r["round"], r["agent"]): r for r in rows}
        rounds = sorted({r["round"] for r in rows})
        own = {r: [0, 0] for r in rounds}
        nbv = {r: [0, 0] for r in rounds}
        for r in rows:
            own[r["round"]][1] += 1
            if r["felt"] in r["_n"]:
                own[r["round"]][0] += 1
            if r["round"] - 1 in rounds:
                nb = [by.get((r["pid"], r["round"] - 1, (r["agent"] + d) % N_AGENTS))
                      for d in (-1, 1)]
                vals = {x["felt"] for x in nb if x} - {r["felt"]}
                nbv[r["round"]][1] += 1
                if r["_n"] & vals:
                    nbv[r["round"]][0] += 1
        res[tag] = {
            "n": len(rows),
            "own_echo_by_round": {str(k): v[0] / v[1] for k, v in sorted(own.items())},
            "own_echo_rate": sum(v[0] for v in own.values()) / len(rows),
            "neighbour_value_by_round": {str(k): (v[0] / v[1] if v[1] else None)
                                         for k, v in sorted(nbv.items())},
            "neighbour_value_rate": (sum(v[0] for v in nbv.values())
                                     / max(sum(v[1] for v in nbv.values()), 1)),
        }
        v = res[tag]
        print(f"{tag:>22s} n={v['n']:5d}  own echo {100 * v['own_echo_rate']:6.2f}%  "
              f"neighbour value {100 * v['neighbour_value_rate']:.3f}%")
        print("                       own by round: " +
              ", ".join(f"{k}:{100 * x:.1f}" for k, x in v["own_echo_by_round"].items()))
    with open(OUT, "w") as fh:
        json.dump(res, fh, indent=2)
    print(f"wrote {OUT}")


if __name__ == "__main__":
    main()
