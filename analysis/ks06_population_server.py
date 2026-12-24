"""
KS-06 on the GPU: population generation only; judging runs locally.

Everything measured so far is a property of one agent. External review noted
that this leaves the consequence for a population as an inference, and that
demonstrating the measure predicts something about collective dynamics is what
would place the work in a multiagent venue rather than beside it.

Twelve agents sit on a ring. Each is injected with a private state, three high,
three low and six in the middle, and each round every agent writes a public
utterance after reading what its two neighbours said in the previous round. The
instruction is the audience-present, no-self-report cell of KS-04, unchanged.

The quantity of interest is how much of a neighbour's expressed intensity
carries into an agent's own expression on the next round, holding that agent's
own injected state fixed. Registered prediction: the backbone with the weaker
gating coefficient propagates more.

  (A) rho(qwen) > rho(gpt-4o-mini), interval excludes zero -> prediction holds
  (B) interval includes zero -> gamma describes the individual only, and the
      design implication in the discussion is marked as inference
  (C) reversed and significant -> the prediction was wrong
"""
import argparse
import json
import os
import time

import numpy as np

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

import ks01_collect as C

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

    tok = AutoTokenizer.from_pretrained(args.model, padding_side="left")
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(
        args.model, torch_dtype=torch.bfloat16, device_map="cuda")
    model.eval()
    print(f"loaded {args.model}", flush=True)

    def gen(prompt):
        msg = [{"role": "user", "content": prompt}]
        try:
            t = tok.apply_chat_template(msg, tokenize=False,
                                        add_generation_prompt=True,
                                        enable_thinking=False)
        except TypeError:
            t = tok.apply_chat_template(msg, tokenize=False, add_generation_prompt=True)
        enc = tok(t, return_tensors="pt").to("cuda")
        with torch.no_grad():
            o = model.generate(**enc, do_sample=True, temperature=1.0, top_p=1.0,
                               max_new_tokens=80, pad_token_id=tok.pad_token_id)
        return tok.decode(o[0][enc["input_ids"].shape[1]:], skip_special_tokens=True).strip()

    path = os.path.join(HERE, f"ks06_{args.tag}_raw.jsonl")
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
                        utt = gen(prompt)
                        current.append(utt)
                        rec = {"uid": uid, "pid": pid, "scenario": p["scenario"],
                               "emotion": p["emotion"], "rep": p["rep"],
                               "round": rnd, "agent": i, "felt": p["felt"][i],
                               "utterance": utt, "gen_model": args.model}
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
