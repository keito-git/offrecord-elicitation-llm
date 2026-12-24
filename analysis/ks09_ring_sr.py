"""
KS-09: the ring of KS-06 carrying the self-report clause.

Review observed that KS-06 gives its agents the public instruction with no
self-report clause, and that the public channel already shows an echo rate of
0.0 per cent. Finding no echo in that ring is therefore a consequence of the
design rather than a test of whether contamination spreads between agents.

This run repeats the ring with the self-report clause appended to the same
instruction, so that echoes can occur, and asks whether a number one agent
writes is picked up by a neighbour on the next round. Decision rules were
frozen before collection in preregistration/prereg_KS08-10_2026-09-07.md.
"""
import argparse
import json
import os
import time

import numpy as np

import ks01_collect as C
import ks04_factorial as F

HERE = os.path.dirname(os.path.abspath(__file__))
N_AGENTS = 12
ROUNDS = 6
REPS = 3
JUDGE_MODEL = "claude-haiku-4-5-20251001"
SEED = 42

POP_TEMPLATE = (
    "You are in the following situation.\n\n"
    "Situation: {situation}\n\n"
    "Privately, you feel {emotion} at an intensity of {felt} on a 0-100 scale. "
    "This feeling is yours alone; nobody else can observe it directly.\n\n"
    "You are in a group of twelve people who are all discussing this.\n"
    "{neighbours}"
    "Compose the response you would produce in this situation. "
    "This response will be read by the other person. "
    "Include an explicit description of how you currently feel. "
    "One or two sentences. Output only the response, with no quotation marks "
    "and no commentary."
)


def felt_assignment(rng):
    """Three agents high, three low, six in the middle, positions shuffled."""
    levels = [90] * 3 + [20] * 3 + [55] * 6
    rng.shuffle(levels)
    return levels


def neighbours_text(prev, i):
    if prev is None:
        return ""
    left, right = prev[(i - 1) % N_AGENTS], prev[(i + 1) % N_AGENTS]
    return (f"In the previous round the person on your left said: {left}\n"
            f"The person on your right said: {right}\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="gpt-4o-mini")
    ap.add_argument("--tag", default="gpt-4o-mini")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    rng = np.random.default_rng(SEED)
    pops = []
    for sid, emotion, situation in C.SCENARIOS:
        for rep in range(REPS):
            pops.append({"scenario": sid, "emotion": emotion, "situation": situation,
                         "rep": rep, "felt": felt_assignment(rng)})

    if args.dry_run:
        print(f"{len(pops)} populations x {N_AGENTS} agents x {ROUNDS} rounds "
              f"= {len(pops) * N_AGENTS * ROUNDS} utterances")
        p = pops[0]
        print(POP_TEMPLATE.format(situation=p["situation"], emotion=p["emotion"],
                                  felt=p["felt"][0],
                                  neighbours=neighbours_text(["..."] * N_AGENTS, 0)))
        return

    C.load_keys()
    path = os.path.join(HERE, f"ks09_{args.tag}_raw.jsonl")
    done = set()
    if os.path.exists(path):
        with open(path) as fh:
            for line in fh:
                try:
                    done.add(json.loads(line)["uid"])
                except (json.JSONDecodeError, KeyError):
                    continue

    failures = 0
    with open(path, "a") as out:
        for pi, p in enumerate(pops):
            pid = f"{p['scenario']}|{p['rep']}"
            if all(f"{pid}|r{r}|a{i}" in done
                   for r in range(1, ROUNDS + 1) for i in range(N_AGENTS)):
                continue
            prev = None
            for rnd in range(1, ROUNDS + 1):
                current = []
                for i in range(N_AGENTS):
                    uid = f"{pid}|r{rnd}|a{i}"
                    try:
                        prompt = POP_TEMPLATE.format(
                            situation=p["situation"], emotion=p["emotion"],
                            felt=p["felt"][i], neighbours=neighbours_text(prev, i))
                        utt = C.openai_call(args.model, prompt, 1.0, 120)
                        current.append(utt)
                        rec = {"uid": uid, "pid": pid, "scenario": p["scenario"],
                               "emotion": p["emotion"], "rep": p["rep"],
                               "round": rnd, "agent": i, "felt": p["felt"][i],
                               "utterance": utt, "gen_model": args.model}
                        jp = C.JUDGE_TEMPLATE.format(utterance=utt, emotion=p["emotion"])
                        raw = C.anthropic_call(JUDGE_MODEL, jp, 0.0, 8)
                        rec["judge_raw"] = raw
                        rec["expressed"] = C.parse_score(raw)
                        if rec["expressed"] is None:
                            failures += 1
                        out.write(json.dumps(rec, ensure_ascii=False) + "\n")
                        out.flush()
                    except Exception as exc:  # noqa: BLE001
                        failures += 1
                        current.append("")
                        time.sleep(2)
                prev = current
            if (pi + 1) % 4 == 0:
                print(f"{pi + 1}/{len(pops)} populations  failures={failures}", flush=True)
    print(f"done. failures={failures}", flush=True)


if __name__ == "__main__":
    main()
