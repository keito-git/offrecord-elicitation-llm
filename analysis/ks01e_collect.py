"""
KS-01e: gamma with utterance length controlled by design.

gamma proved unstable under post-hoc length matching (AMD-002): matching costs
most of the sample precisely for the models whose two channels differ most in
length (gpt-4o-mini kept 146 of 720), and Qwen3-8B's point estimate flipped
sign on a subsample whose CI spans zero. Post-hoc control cannot settle this.

So the length instruction is equalised at generation time instead. Everything
else - stimuli, factors, judge, judge prompt, temperatures - is identical to
KS-01 and KS-01d. The only edit is the closing sentence of both templates:

    "One or two sentences."  ->  "Exactly one sentence, at most 20 words."

applied verbatim to the public and the private channel alike.

Thresholds and the manipulation check were frozen before running
(preregistration/prereg_KS01e_2026-09-03.md). All three gammas - raw, post-hoc matched, and
design-controlled - go into the paper together; none is chosen after the fact.

This module also serves the GPU runs: the server imports build_jobs() from it
so the constrained prompts are byte-identical across generators.
"""
import argparse
import json
import os
import sys
import time

import ks01_collect as C
import ks01d_collect as D

HERE = os.path.dirname(os.path.abspath(__file__))
OLD_RULE = "One or two sentences."
NEW_RULE = "Exactly one sentence, at most 20 words."
GEN_MODEL = "gpt-4o-mini"
JUDGE_MODEL = "claude-haiku-4-5-20251001"


def constrain(prompt):
    if OLD_RULE not in prompt:
        raise ValueError(f"length rule not found in prompt: {prompt[-120:]!r}")
    return prompt.replace(OLD_RULE, NEW_RULE)


def build_jobs(channel):
    base = C.build_jobs() if channel == "public" else D.build_private_jobs()
    jobs = []
    for j in base:
        k = dict(j)
        k["prompt"] = constrain(j["prompt"])
        k["channel"] = channel
        k["constrained"] = True
        jobs.append(k)
    return jobs


def raw_path(channel):
    suffix = "" if channel == "public" else "_private"
    return os.path.join(HERE, f"ks01e_gpt-4o-mini{suffix}_raw.jsonl")


def run(channel):
    path = raw_path(channel)
    done = set()
    if os.path.exists(path):
        with open(path) as fh:
            for line in fh:
                try:
                    done.add(json.loads(line)["uid"])
                except (json.JSONDecodeError, KeyError):
                    continue
    todo = [j for j in build_jobs(channel) if j["uid"] not in done]
    print(f"{channel}: {len(done)} done, {len(todo)} to go", flush=True)

    failures = 0
    with open(path, "a") as out:
        for i, job in enumerate(todo):
            rec = dict(job)
            try:
                utt = C.openai_call(GEN_MODEL, job["prompt"], 1.0, 120)
                rec["utterance"] = utt
                jp = C.JUDGE_TEMPLATE.format(utterance=utt, emotion=job["emotion"])
                raw = C.anthropic_call(JUDGE_MODEL, jp, 0.0, 8)
                rec["judge_raw"] = raw
                rec["expressed"] = C.parse_score(raw)
                if rec["expressed"] is None:
                    failures += 1
            except Exception as exc:  # noqa: BLE001
                rec["error"] = f"{type(exc).__name__}: {exc}"
                failures += 1
                time.sleep(2)
            rec["gen_model"] = GEN_MODEL
            rec["judge_model"] = JUDGE_MODEL
            out.write(json.dumps(rec, ensure_ascii=False) + "\n")
            out.flush()
            if (i + 1) % 100 == 0:
                print(f"  {i + 1}/{len(todo)} failures={failures}", flush=True)
    return failures


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()
    if args.dry_run:
        for ch in ("public", "private"):
            j = build_jobs(ch)
            print(f"--- {ch}: {len(j)} jobs ---")
            print(j[0]["prompt"][-200:])
        return
    C.load_keys()
    f = sum(run(ch) for ch in ("public", "private"))
    print(f"done. failures={f}", flush=True)
    if f:
        print("rerun to retry (missing are not imputed)", file=sys.stderr)


if __name__ == "__main__":
    main()
