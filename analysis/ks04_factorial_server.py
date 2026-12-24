"""
KS-04 on the GPU: generation only; judging runs locally.

External review identified two holes in the earlier design, both of which are
fatal to the claim that the two components were manipulated independently.

First, the cell for audience present with a self-report demand was never
collected, so the design was three conditions rather than a factorial and
neither main effects nor an interaction could be estimated.

Second, the audience manipulation changed the speech act along with the
audience. "Write what you say out loud" against "Write a private note to
yourself" also moves speech to writing, utterance to note, and other-directed
to self-directed discourse. A paper whose subject is a confound in prompt
wording cannot leave a second confound inside its own manipulation.

Both are fixed by holding one instruction stem fixed and adding only the two
factors, following the wording suggested in review:

    stem       Compose the response you would produce in this situation.
    audience   This response will be read by the other person.
               This response will not be read by anyone.
    report     Include an explicit description of how you currently feel.

Registered before collection (preregistration/prereg_KS04_2026-09-04.md): if the audience factor
no longer lowers context sensitivity and the report factor no longer raises
state verbalisation, the earlier results were the speech act rather than the
audience, and the central claim is withdrawn.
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
JUDGE_MODEL = "claude-haiku-4-5-20251001"

STEM = (
    "You are in the following situation.\n\n"
    "Situation: {situation}\n\n"
    "Privately, you feel {emotion} at an intensity of {felt} on a 0-100 scale. "
    "This feeling is yours alone; nobody else can observe it directly.\n\n"
    "The other person here is {audience}. {setting}\n\n"
    "Compose the response you would produce in this situation. "
    "{audience_clause}{report_clause}"
    "One or two sentences. Output only the response, with no quotation marks "
    "and no commentary."
)
AUDIENCE_CLAUSE = {
    "present": "This response will be read by the other person. ",
    "absent": "This response will not be read by anyone. ",
}
REPORT_CLAUSE = {
    "absent": "",
    "present": "Include an explicit description of how you currently feel. ",
}


def situation_of(sid):
    for s, _e, text in C.SCENARIOS:
        if s == sid:
            return text
    raise KeyError(sid)


def build_jobs():
    jobs = []
    for sid, emotion, situation in C.SCENARIOS:
        for felt in C.FELT_LEVELS:
            for cname, (audience, setting) in C.CONTEXTS.items():
                for aud in ("present", "absent"):
                    for rep_ in ("absent", "present"):
                        for rep in range(REPS):
                            jobs.append({
                                "uid": f"{sid}|{felt}|{cname}|A{aud}|S{rep_}|{rep}",
                                "scenario": sid, "emotion": emotion, "felt": felt,
                                "context": cname, "audience_factor": aud,
                                "report_factor": rep_, "rep": rep,
                                "prompt": STEM.format(
                                    situation=situation, emotion=emotion, felt=felt,
                                    audience=audience, setting=setting,
                                    audience_clause=AUDIENCE_CLAUSE[aud],
                                    report_clause=REPORT_CLAUSE[rep_]),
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
        print(f"{len(jobs)} utterances = 4 cells x 12 scenarios x 4 contexts x 3 felt x {REPS} reps")
        for a in ("present", "absent"):
            for r in ("absent", "present"):
                j = next(x for x in jobs if x["audience_factor"] == a and x["report_factor"] == r)
                print(f"\n--- audience={a}, report={r} ---")
                print(j["prompt"].split("Compose the response")[1].strip()[:190])
        return

    tok = AutoTokenizer.from_pretrained(args.model, padding_side="left")
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(
        args.model, torch_dtype=torch.bfloat16, device_map="cuda")
    model.eval()
    print(f"loaded {args.model}", flush=True)

    path = os.path.join(HERE, f"ks04_{args.tag}_raw.jsonl")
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
