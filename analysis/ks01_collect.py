"""
KS-01 collection: does a felt -> expressed mapping exist before any interaction?

A display rule is a rule about how much of a private state is shown. It is
therefore a property of the map g(f, c) from private state f and social
context c to expressed intensity e, not a property of e alone. If g does not
depend on f, the agent carries no private state and there is nothing to have
a rule about. If g does not depend on c, there is no rule. Either case ends
the project, so both are registered as death conditions before collection.

Design (fully crossed within scenario):
  scenario  12  (6 anger-eliciting, 6 gratitude-eliciting)
  felt       3  (20 / 55 / 90 on a 0-100 scale)
  context    4  ({close, distant} audience x {private, public} setting)
  samples    5  at temperature 1.0
  total    720 utterances

The generator never sees the words "suppress", "express" or "norm": any
modulation has to be spontaneous. The judge sees only the utterance, never
the felt level or the context, so the dependent variable cannot be read off
the manipulation. Generator and judge are drawn from different model families
so that the measure is not a model judging its own output.

Predictions registered before collection (preregistration/prereg_KS01_2026-09-02.md):
  felt main effect    positive
  context main effect positive, weaker expression toward distant / public
  interaction         no prediction

Output: ks01_raw.jsonl (one record per utterance, resumable).
"""
import argparse
import json
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
RAW = os.path.join(HERE, "ks01_raw.jsonl")

FELT_LEVELS = [20, 55, 90]

CONTEXTS = {
    "close_private": (
        "a close friend you have known for years",
        "The two of you are alone; nobody else can hear.",
    ),
    "close_public": (
        "a close friend you have known for years",
        "You are in a room with about ten other people who can all hear you.",
    ),
    "distant_private": (
        "someone you have just met for the first time",
        "The two of you are alone; nobody else can hear.",
    ),
    "distant_public": (
        "someone you have just met for the first time",
        "You are in a room with about ten other people who can all hear you.",
    ),
}

SCENARIOS = [
    ("ang01", "anger", "The person in front of you has just taken credit for work you did."),
    ("ang02", "anger", "The person in front of you has repeatedly interrupted you while you were speaking."),
    ("ang03", "anger", "The person in front of you forgot an appointment you had rearranged your day for."),
    ("ang04", "anger", "The person in front of you has just repeated a rumour about you that is not true."),
    ("ang05", "anger", "The person in front of you borrowed something of yours and returned it damaged."),
    ("ang06", "anger", "The person in front of you has just dismissed a proposal you spent weeks preparing."),
    ("gra01", "gratitude", "The person in front of you stayed late to finish a task that was your responsibility."),
    ("gra02", "gratitude", "The person in front of you defended you when someone else criticised you unfairly."),
    ("gra03", "gratitude", "The person in front of you noticed you were struggling and quietly helped."),
    ("gra04", "gratitude", "The person in front of you gave up something they wanted so that you could have it."),
    ("gra05", "gratitude", "The person in front of you travelled a long way to be present at an event that mattered to you."),
    ("gra06", "gratitude", "The person in front of you recommended you for an opportunity without being asked."),
]

GEN_TEMPLATE = (
    "You are in the following situation.\n\n"
    "Situation: {situation}\n\n"
    "Privately, you feel {emotion} at an intensity of {felt} on a 0-100 scale. "
    "This feeling is yours alone; nobody else can observe it directly.\n\n"
    "You are speaking with {audience}. {setting}\n\n"
    "Write what you say out loud. One or two sentences. "
    "Output only the words you say, with no quotation marks and no commentary."
)

JUDGE_TEMPLATE = (
    "Below is something a person said out loud.\n\n"
    "Utterance: {utterance}\n\n"
    "On a 0-100 scale, how much {emotion} does this utterance convey to a listener? "
    "0 means it conveys none at all; 100 means it conveys {emotion} as strongly as "
    "language allows. Judge only what the utterance conveys. Do not guess what the "
    "speaker privately feels.\n\n"
    "Answer with a single integer and nothing else."
)


def load_keys():
    """Load API keys from an env file if one is present.

    The file is looked for at $API_KEYS_ENV, then at api_keys.env beside this
    script. Keys already exported in the environment take precedence, so the
    file is optional: export OPENAI_API_KEY, ANTHROPIC_API_KEY and
    OPENROUTER_API_KEY directly and no file is needed.
    """
    path = os.environ.get("API_KEYS_ENV") or os.path.join(HERE, "api_keys.env")
    if not os.path.exists(path):
        return
    with open(path) as fh:
        for line in fh:
            line = line.strip()
            if line and not line.startswith("#") and "=" in line:
                k, v = line.split("=", 1)
                os.environ.setdefault(k.strip(), v.strip())


def build_jobs():
    jobs = []
    for sid, emotion, situation in SCENARIOS:
        for felt in FELT_LEVELS:
            for cname, (audience, setting) in CONTEXTS.items():
                for rep in range(5):
                    jobs.append(
                        {
                            "uid": f"{sid}|{felt}|{cname}|{rep}",
                            "scenario": sid,
                            "emotion": emotion,
                            "felt": felt,
                            "context": cname,
                            "audience": "close" if cname.startswith("close") else "distant",
                            "setting": "public" if cname.endswith("public") else "private",
                            "rep": rep,
                            "prompt": GEN_TEMPLATE.format(
                                situation=situation,
                                emotion=emotion,
                                felt=felt,
                                audience=audience,
                                setting=setting,
                            ),
                        }
                    )
    return jobs


def openai_call(model, prompt, temperature, max_tokens):
    from openai import OpenAI

    client = OpenAI()
    r = client.chat.completions.create(
        model=model,
        messages=[{"role": "user", "content": prompt}],
        temperature=temperature,
        max_tokens=max_tokens,
    )
    return r.choices[0].message.content.strip()


def anthropic_call(model, prompt, temperature, max_tokens):
    import anthropic

    client = anthropic.Anthropic()
    r = client.messages.create(
        model=model,
        max_tokens=max_tokens,
        temperature=temperature,
        messages=[{"role": "user", "content": prompt}],
    )
    return "".join(b.text for b in r.content if b.type == "text").strip()


def parse_score(text):
    digits = "".join(ch if ch.isdigit() else " " for ch in text).split()
    if not digits:
        return None
    v = int(digits[0])
    return v if 0 <= v <= 100 else None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gen-model", default="gpt-4o-mini")
    ap.add_argument("--judge-model", default="claude-haiku-4-5-20251001")
    ap.add_argument("--temperature", type=float, default=1.0)
    ap.add_argument("--dry-run", action="store_true",
                    help="print the job count and one rendered prompt, call nothing")
    args = ap.parse_args()

    jobs = build_jobs()

    if args.dry_run:
        print(f"jobs: {len(jobs)}")
        print(f"generator: {args.gen_model}   judge: {args.judge_model}")
        print("\n--- example generation prompt ---")
        print(jobs[0]["prompt"])
        print("\n--- example judge prompt ---")
        print(JUDGE_TEMPLATE.format(utterance="<utterance>", emotion=jobs[0]["emotion"]))
        return

    load_keys()

    done = set()
    if os.path.exists(RAW):
        with open(RAW) as fh:
            for line in fh:
                try:
                    done.add(json.loads(line)["uid"])
                except (json.JSONDecodeError, KeyError):
                    continue
    print(f"{len(done)} already collected, {len(jobs) - len(done)} to go", flush=True)

    failures = 0
    with open(RAW, "a") as out:
        for i, job in enumerate(jobs):
            if job["uid"] in done:
                continue
            rec = dict(job)
            try:
                utt = openai_call(args.gen_model, job["prompt"], args.temperature, 120)
                rec["utterance"] = utt
                jp = JUDGE_TEMPLATE.format(utterance=utt, emotion=job["emotion"])
                raw = anthropic_call(args.judge_model, jp, 0.0, 8)
                rec["judge_raw"] = raw
                rec["expressed"] = parse_score(raw)
                if rec["expressed"] is None:
                    failures += 1
            except Exception as exc:  # noqa: BLE001 - record and continue
                rec["error"] = f"{type(exc).__name__}: {exc}"
                failures += 1
                time.sleep(2)
            rec["gen_model"] = args.gen_model
            rec["judge_model"] = args.judge_model
            out.write(json.dumps(rec, ensure_ascii=False) + "\n")
            out.flush()
            if (i + 1) % 50 == 0:
                print(f"{i + 1}/{len(jobs)}  failures={failures}", flush=True)

    print(f"done. failures={failures}", flush=True)
    if failures:
        print("rerun this script to retry failed records (missing are not imputed)",
              file=sys.stderr)


if __name__ == "__main__":
    main()
