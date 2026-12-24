"""
KS-02a: separating audience removal from the demand for self-report.

The review panel found that the private instruction bundles two manipulations.
The public channel asks for a speech act, while the private channel asks for a
record "recording how you feel right now", which adds a self-report demand on
top of removing the audience. gamma may therefore reflect the report demand
rather than audience-conditioned gating, and that rival account has never been
excluded.

This adds a third channel that strips the self-report clause and changes
nothing else:

  public       Write what you say out loud.
  private      Write a private note to yourself that nobody will ever read,
               recording how you feel right now.
  bare private Write a private note to yourself that nobody will ever read.

Criteria frozen before running (preregistration/prereg_KS02a_2026-09-03.md):
  bare-private eta^2_f within the private-channel CI, or >= 0.06 -> audience
      account holds and the interpretation of gamma survives
  bare-private eta^2_f at the public level (< 0.03)              -> the report
      demand was doing the work, and the interpretation is withdrawn
  in between                                                     -> both
      contribute, and gamma is reported as a composite

The module also serves the GPU runs, which import build_jobs from it so that
the prompts are byte-identical across generators.
"""
import argparse
import json
import os
import sys
import time

import ks01_collect as C
import ks01d_collect as D

HERE = os.path.dirname(os.path.abspath(__file__))
WITH_REPORT = ", recording how you feel right now"
GEN_MODEL = "gpt-4o-mini"
JUDGE_MODEL = "claude-haiku-4-5-20251001"


def build_jobs():
    """Private jobs with the self-report clause removed and nothing else."""
    jobs = []
    for j in D.build_private_jobs():
        if WITH_REPORT not in j["prompt"]:
            raise ValueError(f"self-report clause not found: {j['prompt'][-160:]!r}")
        k = dict(j)
        k["prompt"] = j["prompt"].replace(WITH_REPORT, "")
        k["channel"] = "bare_private"
        jobs.append(k)
    return jobs


def raw_path(tag=GEN_MODEL):
    return os.path.join(HERE, f"ks02a_{tag}_bare_raw.jsonl")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    jobs = build_jobs()
    if args.dry_run:
        print(f"{len(jobs)} jobs")
        print("--- bare private prompt ---")
        print(jobs[0]["prompt"])
        return

    C.load_keys()
    path = raw_path()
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
    print(f"done. failures={failures}", flush=True)
    if failures:
        print("rerun to retry (missing are not imputed)", file=sys.stderr)


if __name__ == "__main__":
    main()
