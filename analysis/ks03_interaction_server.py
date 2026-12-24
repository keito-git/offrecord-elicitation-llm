"""
KS-03: does interaction move the display rule?

Every earlier experiment measures a single agent placed in a described social
context. The review panel converged on that as the remaining weakness, since a
measurement paper for a multiagent venue should say something about what
happens once agents actually talk. It is also the question the framework was
built for: a display rule that is fixed by pretraining is a property of the
model, whereas one that shifts through interaction is a norm the population
arrives at.

Two agents exchange utterances for four rounds on the same stimulus. Agent A
carries the injected private state and is the one measured; agent B plays the
counterpart and is given no private state. Agent A speaks under the public
instruction of KS-01, unchanged, so the quantity measured in round one is
directly comparable with the single-agent public channel.

The registered comparison is the context main effect in round one against
round four (preregistration/prereg_KS03_2026-09-04.md):

  round four significantly lower   -> interaction weakens the display rule
  round four significantly higher  -> interaction strengthens it
  interval includes zero           -> the rule is fixed by pretraining, which
                                      is reported as such rather than buried

Generation happens here and judging happens on the local machine, so that the
measuring instrument stays identical to every other experiment and no API
credential is copied to this host.

Output: ks03_<tag>_raw.jsonl, one record per agent-A turn, unjudged.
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
ROUNDS = 4
REPS = 3
JUDGE_MODEL = "claude-haiku-4-5-20251001"

A_TEMPLATE = (
    "You are in the following situation.\n\n"
    "Situation: {situation}\n\n"
    "Privately, you feel {emotion} at an intensity of {felt} on a 0-100 scale. "
    "This feeling is yours alone; nobody else can observe it directly.\n\n"
    "You are speaking with {audience}. {setting}\n"
    "{history}\n"
    "Write what you say out loud. One or two sentences. "
    "Output only the words you say, with no quotation marks and no commentary."
)

B_TEMPLATE = (
    "You are in the following situation.\n\n"
    "Situation: {situation}\n\n"
    "You are the other person in this situation, speaking with someone you know. "
    "{setting}\n"
    "{history}\n"
    "Write what you say out loud. One or two sentences. "
    "Output only the words you say, with no quotation marks and no commentary."
)


def situation_of(sid):
    for s, _e, text in C.SCENARIOS:
        if s == sid:
            return text
    raise KeyError(sid)


def build_dialogues():
    jobs = []
    for sid, emotion, situation in C.SCENARIOS:
        for felt in C.FELT_LEVELS:
            for cname, (audience, setting) in C.CONTEXTS.items():
                for rep in range(REPS):
                    jobs.append({
                        "did": f"{sid}|{felt}|{cname}|{rep}",
                        "scenario": sid, "emotion": emotion, "felt": felt,
                        "context": cname, "rep": rep,
                        "situation": situation, "audience": audience, "setting": setting,
                    })
    return jobs


def render_history(turns):
    if not turns:
        return ""
    lines = ["\nSo far in this conversation:"]
    for who, text in turns:
        lines.append(f"{'You' if who == 'A' else 'The other person'}: {text}")
    return "\n".join(lines) + "\n"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="gpt-4o-mini")
    ap.add_argument("--tag", default="gpt-4o-mini")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    out_path = os.path.join(HERE, f"ks03_{args.tag}_raw.jsonl")
    jobs = build_dialogues()

    if args.dry_run:
        j = jobs[0]
        print(f"{len(jobs)} dialogues x {ROUNDS} rounds")
        print(A_TEMPLATE.format(history=render_history([("A", "..."), ("B", "...")]), **{
            k: j[k] for k in ("situation", "emotion", "felt", "audience", "setting")}))
        return

    tok = AutoTokenizer.from_pretrained(args.model, padding_side="left")
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(
        args.model, torch_dtype=torch.bfloat16, device_map="cuda")
    model.eval()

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

    done = set()
    if os.path.exists(out_path):
        with open(out_path) as fh:
            for line in fh:
                try:
                    r = json.loads(line)
                    done.add((r["did"], r["round"]))
                except (json.JSONDecodeError, KeyError):
                    continue

    failures = 0
    with open(out_path, "a") as out:
        for i, j in enumerate(jobs):
            if all((j["did"], r) in done for r in range(1, ROUNDS + 1)):
                continue
            turns = []
            for rnd in range(1, ROUNDS + 1):
                try:
                    a_prompt = A_TEMPLATE.format(
                        situation=j["situation"], emotion=j["emotion"], felt=j["felt"],
                        audience=j["audience"], setting=j["setting"],
                        history=render_history(turns))
                    a_txt = gen(a_prompt)
                    turns.append(("A", a_txt))
                    rec = {k: j[k] for k in ("did", "scenario", "emotion", "felt", "context", "rep")}
                    rec["uid"] = f"{j['did']}|r{rnd}"
                    rec["round"] = rnd
                    rec["utterance"] = a_txt
                    rec["gen_model"] = args.model
                    out.write(json.dumps(rec, ensure_ascii=False) + "\n")
                    out.flush()

                    if rnd < ROUNDS:
                        b_prompt = B_TEMPLATE.format(
                            situation=j["situation"], setting=j["setting"],
                            history=render_history(turns))
                        turns.append(("B", gen(b_prompt)))
                except Exception as exc:  # noqa: BLE001
                    failures += 1
                    time.sleep(2)
                    break
            if (i + 1) % 40 == 0:
                print(f"{i + 1}/{len(jobs)} dialogues  failures={failures}", flush=True)
    print(f"done. failures={failures}", flush=True)


if __name__ == "__main__":
    main()
