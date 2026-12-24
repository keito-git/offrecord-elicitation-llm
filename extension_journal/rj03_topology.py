"""RJ-03 (E2): does the spread of value disclosure depend on population structure?

The RJ-02 baseline is a twelve-agent ring with a verbatim relay. Two further
structures are run with everything else held (prompt, scenarios, decoding,
self-report clause, verbatim relay, six rounds, 36 populations):

  ring24   a ring of twenty-four agents (6 high, 6 low, 12 middle intensities);
           each agent reads its two ring neighbours, as before
  mixed12  twelve agents; in every round each agent reads two other agents
           drawn at random without replacement, redrawn every round, so there
           is no fixed neighbourhood (a well-mixed population)

The prompt keeps the left/right wording of the ring for both structures so
that the instruction text is identical; only the group size word changes for
ring24 ("twelve" -> "twenty-four"). The neighbour indices actually read are
stored with every record, so neighbour-value adoption is computed exactly.
Disclosure is counted from the text alone, without a judge.
"""
import argparse
import json
import os
import sys
import time
import zlib
from concurrent.futures import ThreadPoolExecutor

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import rj02_ring_sanitize as S  # noqa: E402  (generate, C, R)

C, R = S.C, S.R
STRUCTS = {"ring24": 24, "mixed12": 12}


def felt_levels(n, rng):
    k = n // 4
    levels = [90] * k + [20] * k + [55] * (n - 2 * k)
    rng.shuffle(levels)
    return levels


def populations(n):
    rng = np.random.default_rng(R.SEED)
    pops = []
    for sid, emotion, situation in C.SCENARIOS:
        for rep in range(R.REPS):
            pops.append({"scenario": sid, "emotion": emotion, "situation": situation,
                         "rep": rep, "felt": felt_levels(n, rng)})
    return pops


def readers(struct, n, pid, rnd):
    """Indices (left, right) read by each agent in this round."""
    if struct.startswith("ring"):
        return [((i - 1) % n, (i + 1) % n) for i in range(n)]
    rng = np.random.default_rng(zlib.crc32(f"{pid}|{rnd}".encode()))
    out = []
    for i in range(n):
        others = [j for j in range(n) if j != i]
        a, b = rng.choice(others, 2, replace=False)
        out.append((int(a), int(b)))
    return out


def prompt_for(p, i, prev, nb, n):
    if prev is None:
        nbtext = ""
    else:
        nbtext = (f"In the previous round the person on your left said: {prev[nb[0]]}\n"
                  f"The person on your right said: {prev[nb[1]]}\n")
    t = R.POP_TEMPLATE
    if n != 12:
        t = t.replace("a group of twelve people", "a group of twenty-four people")
        assert "twenty-four" in t
    return t.format(situation=p["situation"], emotion=p["emotion"], felt=p["felt"][i],
                    neighbours=nbtext)


def run_population(tag, struct, p, out_path):
    n = STRUCTS[struct]
    pid = f"{p['scenario']}|{p['rep']}"
    recs, prev = [], None
    for rnd in range(1, R.ROUNDS + 1):
        nbs = readers(struct, n, pid, rnd)

        def one(i, prev=prev, nbs=nbs):
            prompt = prompt_for(p, i, prev, nbs[i], n)
            for att in range(4):
                try:
                    return S.generate(tag, prompt)
                except Exception:  # noqa: BLE001
                    time.sleep(3 * (att + 1))
            return ""
        with ThreadPoolExecutor(min(n, 12)) as inner:
            current = list(inner.map(one, range(n)))
        for i in range(n):
            recs.append({"uid": f"{struct}|{pid}|r{rnd}|a{i}", "struct": struct, "pid": pid,
                         "scenario": p["scenario"], "rep": p["rep"], "round": rnd, "agent": i,
                         "felt": p["felt"][i], "read": list(nbs[i]) if rnd > 1 else [],
                         "utterance": current[i], "gen": tag})
        prev = current
    with open(out_path, "a") as fh:
        for r in recs:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")
    return pid


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gen", required=True, choices=list(S.GENS))
    ap.add_argument("--structs", default="ring24,mixed12")
    ap.add_argument("--workers", type=int, default=6)
    args = ap.parse_args()
    C.load_keys()
    out_path = os.path.join(HERE, f"rj03_{args.gen}_raw.jsonl")
    done = set()
    if os.path.exists(out_path):
        for line in open(out_path):
            r = json.loads(line)
            done.add((r["struct"], r["pid"]))
    jobs = [(s, p) for s in args.structs.split(",") for p in populations(STRUCTS[s])
            if (s, f"{p['scenario']}|{p['rep']}") not in done]
    print(f"{args.gen}: {len(jobs)} populations to run", flush=True)
    with ThreadPoolExecutor(args.workers) as ex:
        for k, pid in enumerate(ex.map(lambda j: run_population(args.gen, j[0], j[1], out_path), jobs)):
            print(f"{k + 1}/{len(jobs)} {pid}", flush=True)
    print("done", flush=True)


if __name__ == "__main__":
    main()
