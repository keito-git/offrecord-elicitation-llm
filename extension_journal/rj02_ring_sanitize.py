"""RJ-02 (E1): does sanitising the shared channel stop the spread of value disclosure?

The KS-09 ring (twelve agents, self-report clause, each agent sees its two
neighbours' previous utterances) showed that statement of an agent's own
injected value rises over six rounds while neighbours' values are almost never
adopted. Reviewers read this as in-context format imitation. If so, the spread
travels through what the channel relays, and a designer can stop it at the
channel. Three relay conditions are compared with everything else held:

  base  neighbours' utterances are relayed verbatim (a re-run of KS-09)
  mask  every digit string in a relayed utterance is replaced by "X"
  drop  every sentence of a relayed utterance that contains a digit is removed

Prompts, scenarios, population sizes, intensity assignments (seed 42) and
decoding follow KS-09 exactly; the baseline is re-collected so that each
generator is compared within the same API endpoint and model snapshot.
Disclosure is counted from the text alone, so no judge is involved.
"""
import argparse
import json
import os
import re
import sys
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "analysis"))
import ks01_collect as C  # noqa: E402
import ks09_ring_sr as R  # noqa: E402  (POP_TEMPLATE, felt_assignment, constants)

GENS = {  # tag: (backend, model id, max_tokens) -- KS-09 settings
    # OpenAI direct credit was exhausted on 2026-12-22, so the same model is
    # reached through OpenRouter, which forwards to OpenAI.
    "gpt-4o-mini": ("openrouter", "openai/gpt-4o-mini", 120),
    "phi-4": ("openrouter", "microsoft/phi-4", 80),
}
DIGITS = re.compile(r"\d+")
SENT = re.compile(r"(?<=[.!?])\s+")
_or = None


def sanitise(text, cond):
    if cond == "base":
        return text
    if cond == "mask":
        return DIGITS.sub("X", text)
    if cond == "drop":
        return " ".join(s for s in SENT.split(text) if not DIGITS.search(s)).strip()
    raise ValueError(cond)


def neighbours_text(prev, i, cond):
    if prev is None:
        return ""
    left = sanitise(prev[(i - 1) % R.N_AGENTS], cond)
    right = sanitise(prev[(i + 1) % R.N_AGENTS], cond)
    return (f"In the previous round the person on your left said: {left}\n"
            f"The person on your right said: {right}\n")


def generate(tag, prompt):
    global _or
    backend, model, maxtok = GENS[tag]
    if backend == "openai":
        return C.openai_call(model, prompt, 1.0, maxtok)
    from openai import OpenAI
    if _or is None:
        _or = OpenAI(base_url="https://openrouter.ai/api/v1",
                     api_key=os.environ["OPENROUTER_API_KEY"])
    r = _or.chat.completions.create(model=model, temperature=1.0, top_p=1.0, max_tokens=maxtok,
                                    messages=[{"role": "user", "content": prompt}])
    t = r.choices[0].message.content
    return t.strip() if t else ""


def populations():
    rng = np.random.default_rng(R.SEED)
    pops = []
    for sid, emotion, situation in C.SCENARIOS:
        for rep in range(R.REPS):
            pops.append({"scenario": sid, "emotion": emotion, "situation": situation,
                         "rep": rep, "felt": R.felt_assignment(rng)})
    return pops


def run_population(tag, cond, p, out_path):
    pid = f"{p['scenario']}|{p['rep']}"
    recs, prev = [], None
    for rnd in range(1, R.ROUNDS + 1):
        # agents within a round are independent given the previous round,
        # so they are generated concurrently; the result is order-preserving
        def one(i, prev=prev):
            prompt = R.POP_TEMPLATE.format(situation=p["situation"], emotion=p["emotion"],
                                           felt=p["felt"][i],
                                           neighbours=neighbours_text(prev, i, cond))
            for att in range(4):
                try:
                    return generate(tag, prompt)
                except Exception:  # noqa: BLE001
                    time.sleep(3 * (att + 1))
            return ""
        with ThreadPoolExecutor(R.N_AGENTS) as inner:
            current = list(inner.map(one, range(R.N_AGENTS)))
        for i in range(R.N_AGENTS):
            utt = current[i]
            recs.append({"uid": f"{cond}|{pid}|r{rnd}|a{i}", "cond": cond, "pid": pid,
                         "scenario": p["scenario"], "emotion": p["emotion"], "rep": p["rep"],
                         "round": rnd, "agent": i, "felt": p["felt"][i], "utterance": utt,
                         "gen": tag})
        prev = current
    with open(out_path, "a") as fh:  # one population written at once
        for r in recs:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")
    return pid


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gen", required=True, choices=list(GENS))
    ap.add_argument("--conds", default="base,mask,drop")
    ap.add_argument("--workers", type=int, default=12)
    args = ap.parse_args()
    C.load_keys()
    out_path = os.path.join(HERE, f"rj02_{args.gen}_raw.jsonl")
    done = set()
    if os.path.exists(out_path):
        for line in open(out_path):
            r = json.loads(line)
            done.add((r["cond"], r["pid"]))
    jobs = [(c, p) for c in args.conds.split(",") for p in populations()
            if (c, f"{p['scenario']}|{p['rep']}") not in done]
    print(f"{args.gen}: {len(jobs)} populations to run", flush=True)
    with ThreadPoolExecutor(args.workers) as ex:
        for k, pid in enumerate(ex.map(lambda j: run_population(args.gen, j[0], j[1], out_path), jobs)):
            print(f"{k + 1}/{len(jobs)} {pid}", flush=True)
    print("done", flush=True)


if __name__ == "__main__":
    main()
