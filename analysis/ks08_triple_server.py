"""
KS-08: the self-report half of the full audience x register x self-report design, with the self-report clause held absent.

External review of KS-04 identified a residual gap. The KS-04 stem, "Compose
the response you would produce in this situation", is a third speech act: it
matches neither the public side of the conventional contrast ("say out loud")
nor the private side ("write a private note to yourself"). What KS-04 therefore
established is that the audience clause does not lower context sensitivity
under that stem, which is weaker than the claim that the reduction observed
under the conventional contrast carries no audience component. KS-04 also
reports an interaction between its two clauses, so additivity across stems
cannot be assumed.

This study crosses the register directly with the audience:

    register  spoken  Compose what you would say out loud in this situation.
              note    Compose the note you would write in this situation.
    audience  present What you produce will be read by the other person.
              absent  What you produce will not be read by anyone.

The self-report clause is absent throughout, so the only factors are the two
above. Decision rules were frozen before collection in preregistration/prereg_KS07_2026-09-07.md.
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
# KS-07 collected the self-report-absent half of the design. This run collects the
# self-report-present half, so that the two together form a complete 2x2x2.
REPORT_CLAUSE = "Include an explicit description of how you currently feel. "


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
                for reg in ("spoken", "note"):
                    for aud in ("present", "absent"):
                        for rep in range(REPS):
                            jobs.append({
                                "uid": f"{sid}|{felt}|{cname}|R{reg}|A{aud}|Spresent|{rep}",
                                "scenario": sid, "emotion": emotion, "felt": felt,
                                "context": cname, "register_factor": reg,
                                "audience_factor": aud, "report_factor": "present",
                                "rep": rep,
                                "prompt": STEM.format(
                                    situation=situation, emotion=emotion, felt=felt,
                                    audience=audience, setting=setting,
                                    register_stem=REGISTER_STEM[reg],
                                    audience_clause=AUDIENCE_CLAUSE[aud] + REPORT_CLAUSE),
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

    path = os.path.join(HERE, f"ks08_{args.tag}_raw.jsonl")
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
