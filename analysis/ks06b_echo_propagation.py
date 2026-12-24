"""KS-06b: does the measurement contamination reach the population?

The self-report clause opens a mechanical route into the measurement, because
an agent asked to record how it feels sometimes restates the injected value
verbatim (KS-02b). The ring of KS-06 lets that route be followed one step
further: agents there write public utterances and read what their two
neighbours wrote in the previous round, so a number placed in one agent's text
can in principle be copied into a neighbour's next turn.

Two quantities are counted directly from the text, with no judge involved.

  own echo        the agent's own injected value appears in its utterance
  carried number  any standalone two-digit number appears in the utterance,
                  and the same number appeared in a neighbour's previous round

The second is deliberately broader than the first: it counts a number arriving
from a neighbour even when it is not that agent's own injected value, which is
the form contamination would take if it spread.
"""
import json
import os
import re
from collections import defaultdict

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "ks06b_echo_propagation.json")
N_AGENTS = 12
# The count is over utterance text only, so a raw file serves when the judged
# one is absent; the two contain the same utterances.
FILES = {
    "gpt-4o-mini": ["ks06_gpt-4o-mini_judged.jsonl", "ks06_gpt-4o-mini_raw.jsonl"],
    "qwen3-8b": ["ks06_qwen3-8b_judged.jsonl", "ks06_qwen3-8b_raw.jsonl"],
}
NUM = re.compile(r"\b(\d{1,3})\b")


def load(path):
    rows = []
    with open(path) as fh:
        for line in fh:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def main():
    res = {}
    for tag, fname in FILES.items():
        path = next((os.path.join(HERE, f) for f in fname
                     if os.path.exists(os.path.join(HERE, f))), None)
        if path is None:
            print(f"{tag}: no ring file present, skipped")
            continue
        rows = load(path)
        # index by population, round, agent
        by = {}
        for r in rows:
            by[(r["pid"], r["round"], r["agent"])] = r
        rounds = sorted({r["round"] for r in rows})
        own_echo = 0
        carried = 0
        any_number = 0
        total = 0
        for r in rows:
            utt = str(r.get("utterance") or "")
            nums = {int(x) for x in NUM.findall(utt)}
            total += 1
            if nums:
                any_number += 1
            if r["felt"] in nums:
                own_echo += 1
            prev = r["round"] - 1
            if prev in rounds:
                nb = set()
                for j in ((r["agent"] - 1) % N_AGENTS, (r["agent"] + 1) % N_AGENTS):
                    p = by.get((r["pid"], prev, j))
                    if p:
                        nb |= {int(x) for x in NUM.findall(str(p.get("utterance") or ""))}
                if nums & nb:
                    carried += 1
        res[tag] = {
            "n": total,
            "own_echo_rate": own_echo / total,
            "any_number_rate": any_number / total,
            "carried_number_rate": carried / total,
        }
        print(f"{tag:>13s} n={total:5d} own echo {100 * own_echo / total:5.2f}%  "
              f"any number {100 * any_number / total:5.2f}%  "
              f"number carried from a neighbour {100 * carried / total:5.2f}%")
    with open(OUT, "w") as fh:
        json.dump(res, fh, indent=2)
    print(f"wrote {OUT}")


if __name__ == "__main__":
    main()
