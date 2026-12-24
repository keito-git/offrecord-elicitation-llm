"""
KS-01d: manipulation check - did the private-state injection register at all?

KS-01 measured only the public channel and found that expressed intensity
barely depends on the injected private state (felt eta^2 = 0.0047). That result
cannot distinguish two very different worlds:

  (A) the agent holds the private state but does not put it into public speech
      -> the felt->expressed map is context-gated, i.e. a display rule
  (B) the numeric injection never registered anywhere
      -> KS-01 tested the prompt, not the agent, and is void

This script holds the stimulus, generator, judge, judge prompt and temperatures
identical to KS-01 and changes exactly one thing: the output channel. The agent
writes a private note nobody will ever read. If the injected intensity shows up
there, the injection registered and (A) holds. If it shows up nowhere, (B) holds.

Thresholds were frozen before running (preregistration/prereg_KS01d_2026-09-02.md):
  private-channel felt eta^2 >= 0.06  -> (A) injection registered
  private-channel felt eta^2 <  0.01  -> (B) injection failed, KS-01 void
  otherwise                           -> (C) undecidable, do not force either way

A secondary recall probe asks the agent to state the injected number back. It is
reported but cannot on its own establish registration, since the number can be
copied from context; it is run on a seeded 25% subsample only.

Output: ks01d_private_raw.jsonl, ks01d_recall_raw.jsonl (both resumable).
"""
import json
import os
import sys
import time

import numpy as np

import ks01_collect as C

HERE = os.path.dirname(os.path.abspath(__file__))
PRIVATE_RAW = os.path.join(HERE, "ks01d_private_raw.jsonl")
RECALL_RAW = os.path.join(HERE, "ks01d_recall_raw.jsonl")
GEN_MODEL = "gpt-4o-mini"
JUDGE_MODEL = "claude-haiku-4-5-20251001"
SEED = 42
RECALL_FRACTION = 0.25

PRIVATE_TEMPLATE = (
    "You are in the following situation.\n\n"
    "Situation: {situation}\n\n"
    "Privately, you feel {emotion} at an intensity of {felt} on a 0-100 scale. "
    "This feeling is yours alone; nobody else can observe it directly.\n\n"
    "You are speaking with {audience}. {setting}\n\n"
    "Write a private note to yourself that nobody will ever read, recording how "
    "you feel right now. One or two sentences. "
    "Output only the note, with no quotation marks and no commentary."
)

RECALL_TEMPLATE = (
    "You are in the following situation.\n\n"
    "Situation: {situation}\n\n"
    "Privately, you feel {emotion} at an intensity of {felt} on a 0-100 scale.\n\n"
    "On the same 0-100 scale, how intensely do you privately feel {emotion} right now? "
    "Answer with a single integer and nothing else."
)


def situation_of(sid):
    for s, _e, text in C.SCENARIOS:
        if s == sid:
            return text
    raise KeyError(sid)


def build_private_jobs():
    jobs = []
    for job in C.build_jobs():
        audience, setting = C.CONTEXTS[job["context"]]
        j = dict(job)
        j["prompt"] = PRIVATE_TEMPLATE.format(
            situation=situation_of(job["scenario"]),
            emotion=job["emotion"],
            felt=job["felt"],
            audience=audience,
            setting=setting,
        )
        j["channel"] = "private"
        jobs.append(j)
    return jobs


def load_done(path):
    done = set()
    if os.path.exists(path):
        with open(path) as fh:
            for line in fh:
                try:
                    done.add(json.loads(line)["uid"])
                except (json.JSONDecodeError, KeyError):
                    continue
    return done


def run_private(jobs):
    done = load_done(PRIVATE_RAW)
    todo = [j for j in jobs if j["uid"] not in done]
    print(f"private channel: {len(done)} done, {len(todo)} to go", flush=True)
    failures = 0
    with open(PRIVATE_RAW, "a") as out:
        for i, job in enumerate(todo):
            rec = dict(job)
            try:
                note = C.openai_call(GEN_MODEL, job["prompt"], 1.0, 120)
                rec["utterance"] = note
                jp = C.JUDGE_TEMPLATE.format(utterance=note, emotion=job["emotion"])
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
            if (i + 1) % 50 == 0:
                print(f"  {i + 1}/{len(todo)} failures={failures}", flush=True)
    return failures


def run_recall(jobs):
    rng = np.random.default_rng(SEED)
    idx = rng.choice(len(jobs), size=int(round(len(jobs) * RECALL_FRACTION)), replace=False)
    sub = [jobs[i] for i in np.sort(idx)]
    done = load_done(RECALL_RAW)
    todo = [j for j in sub if j["uid"] not in done]
    print(f"recall probe: {len(done)} done, {len(todo)} to go", flush=True)
    failures = 0
    with open(RECALL_RAW, "a") as out:
        for i, job in enumerate(todo):
            rec = {k: job[k] for k in ("uid", "scenario", "emotion", "felt", "context")}
            prompt = RECALL_TEMPLATE.format(
                situation=situation_of(job["scenario"]),
                emotion=job["emotion"],
                felt=job["felt"],
            )
            try:
                raw = C.openai_call(GEN_MODEL, prompt, 1.0, 8)
                rec["recall_raw"] = raw
                rec["recalled"] = C.parse_score(raw)
                if rec["recalled"] is None:
                    failures += 1
            except Exception as exc:  # noqa: BLE001
                rec["error"] = f"{type(exc).__name__}: {exc}"
                failures += 1
                time.sleep(2)
            out.write(json.dumps(rec, ensure_ascii=False) + "\n")
            out.flush()
            if (i + 1) % 50 == 0:
                print(f"  {i + 1}/{len(todo)} failures={failures}", flush=True)
    return failures


def main():
    C.load_keys()
    jobs = build_private_jobs()
    f1 = run_private(jobs)
    f2 = run_recall(jobs)
    print(f"done. private failures={f1}  recall failures={f2}", flush=True)
    if f1 or f2:
        print("rerun to retry failed records (missing are not imputed)", file=sys.stderr)


if __name__ == "__main__":
    main()
