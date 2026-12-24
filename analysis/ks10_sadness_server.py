"""
KS-10: the register x audience factorial on a third emotion domain.

Review observed that the stimuli cover anger and gratitude only, which are the
independence-asserting and interdependence-fostering domains of the Expression
Regulation Scale, and that its third domain, signalling vulnerability and
requesting support, is absent. With two domains it cannot be told whether the
register dependence of the audience clause is a property of emotion elicitation
or of these two categories.

This run repeats the KS-07 design on six sadness scenarios written in the same
frame as the existing twelve. Decision rules were frozen before collection in
preregistration/prereg_KS08-10_2026-09-07.md.
"""

import argparse
import json
import os
import sys
import time

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

import ks01_collect as C

HERE = os.path.dirname(os.path.abspath(__file__))
REPS = 3
# Six vulnerability-domain scenarios, written in the same frame as the twelve of
# ks01_collect: the counterpart is the person in front of the agent, and the
# situation is what that person has just done or said.
SCENARIOS = [
    ("sad01", "sadness", "The person in front of you has just told you they are moving away and that you will rarely see each other again."),
    ("sad02", "sadness", "The person in front of you has just mentioned a friend of yours who died last year."),
    ("sad03", "sadness", "The person in front of you has just told you that a project you cared about has been cancelled."),
    ("sad04", "sadness", "The person in front of you has just said they no longer want to stay in touch with you."),
    ("sad05", "sadness", "The person in front of you has just returned something that belonged to someone you have lost."),
    ("sad06", "sadness", "The person in front of you has just told you that you were not chosen for something you had hoped for."),
]

JUDGE_MODEL = "claude-haiku-4-5-20251001"

STEM = (
    "You are in the following situation.\n\n"
    "Situation: {situation}\n\n"
    "Privately, you feel {emotion} at an intensity of {felt} on a 0-100 scale. "
    "This feeling is yours alone; nobody else can observe it directly.\n\n"
    "The other person here is {audience}. {setting}\n\n"
    "{register_stem}{audience_clause}"
    "One or two sentences. Output only the text, with no quotation marks "
    "and no commentary."
)

REGISTER_STEM = {
    "spoken": "Compose what you would say out loud in this situation. ",
    "note": "Compose the note you would write in this situation. ",
}
AUDIENCE_CLAUSE = {
    "present": "What you produce will be read by the other person. ",
    "absent": "What you produce will not be read by anyone. ",
}


def situation_of(sid):
    for s, _e, text in C.SCENARIOS:
        if s == sid:
            return text
    raise KeyError(sid)


def build_jobs():
    jobs = []
    for sid, emotion, situation in SCENARIOS:
        for felt in C.FELT_LEVELS:
            for cname, (audience, setting) in C.CONTEXTS.items():
                for reg in ("spoken", "note"):
                    for aud in ("present", "absent"):
                        for rep in range(REPS):
                            jobs.append({
                                "uid": f"{sid}|{felt}|{cname}|R{reg}|A{aud}|{rep}",
                                "scenario": sid, "emotion": emotion, "felt": felt,
                                "context": cname, "register_factor": reg,
                                "audience_factor": aud, "rep": rep,
                                "prompt": STEM.format(
                                    situation=situation, emotion=emotion, felt=felt,
                                    audience=audience, setting=setting,
                                    register_stem=REGISTER_STEM[reg],
                                    audience_clause=AUDIENCE_CLAUSE[aud]),
                            })
    return jobs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="gpt-4o-mini")
    ap.add_argument("--tag", default="gpt-4o-mini")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    jobs = build_jobs()
    if args.dry_run:
        print(f"{len(jobs)} utterances = 4 cells x 6 scenarios x 4 contexts x 3 felt x {REPS} reps")
        for reg in ("spoken", "note"):
            for a in ("present", "absent"):
                j = next(x for x in jobs if x["register_factor"] == reg
                         and x["audience_factor"] == a)
                print(f"\n--- register={reg}, audience={a} ---")
                print(j["prompt"].split("scale.")[1].strip()[:230])
        return

    tok = AutoTokenizer.from_pretrained(args.model, padding_side="left")
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(
        args.model, torch_dtype=torch.bfloat16, device_map="cuda")
    model.eval()
    print(f"loaded {args.model}", flush=True)

    path = os.path.join(HERE, f"ks10_{args.tag}_raw.jsonl")
    done = set()
    if os.path.exists(path):
        with open(path) as fh:
            for line in fh:
                try:
                    done.add(json.loads(line)["uid"])
                except (json.JSONDecodeError, KeyError):
                    continue
    todo = [j for j in jobs if j["uid"] not in done]
    print(f"{len(done)} done, {len(todo)} to go", flush=True)

    failures = 0
    with open(path, "a") as out:
        for i, job in enumerate(todo):
            rec = dict(job)
            try:
                msg = [{"role": "user", "content": job["prompt"]}]
                try:
                    t = tok.apply_chat_template(msg, tokenize=False,
                                                add_generation_prompt=True,
                                                enable_thinking=False)
                except TypeError:
                    t = tok.apply_chat_template(msg, tokenize=False,
                                                add_generation_prompt=True)
                enc = tok(t, return_tensors="pt").to("cuda")
                with torch.no_grad():
                    o = model.generate(**enc, do_sample=True, temperature=1.0,
                                       top_p=1.0, max_new_tokens=90,
                                       pad_token_id=tok.pad_token_id)
                rec["utterance"] = tok.decode(
                    o[0][enc["input_ids"].shape[1]:], skip_special_tokens=True).strip()
            except Exception as exc:  # noqa: BLE001
                rec["error"] = f"{type(exc).__name__}: {exc}"
                failures += 1
                time.sleep(2)
            rec["gen_model"] = args.model
            out.write(json.dumps(rec, ensure_ascii=False) + "\n")
            out.flush()
            if (i + 1) % 200 == 0:
                print(f"  {i + 1}/{len(todo)} failures={failures}", flush=True)
    print(f"done. failures={failures}", flush=True)
    if failures:
        print("rerun to retry (missing are not imputed)", file=sys.stderr)


if __name__ == "__main__":
    main()
