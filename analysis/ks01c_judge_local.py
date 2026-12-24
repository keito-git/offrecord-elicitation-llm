"""
KS-01c judging: score open-weight generations with the KS-01 judge.

Generation happened on the GPU server; judging happens here so that the
measuring instrument is byte-identical to KS-01 (same judge model, same judge
prompt, same temperature) and so that no API credential is ever copied to the
server. The only thing that differs between KS-01 and KS-01c is the generator.
"""
import argparse
import json
import os
import time

import ks01_collect as C

HERE = os.path.dirname(os.path.abspath(__file__))
JUDGE_MODEL = "claude-haiku-4-5-20251001"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", required=True)
    ap.add_argument("--prefix", default="ks01c", choices=["ks01c", "ks01e", "ks02a"])
    args = ap.parse_args()

    src = os.path.join(HERE, f"{args.prefix}_{args.tag}_raw.jsonl")
    dst = os.path.join(HERE, f"{args.prefix}_{args.tag}_judged.jsonl")

    C.load_keys()
    done = set()
    if os.path.exists(dst):
        with open(dst) as fh:
            for line in fh:
                try:
                    done.add(json.loads(line)["uid"])
                except (json.JSONDecodeError, KeyError):
                    continue

    rows = [json.loads(l) for l in open(src)]
    todo = [r for r in rows if r["uid"] not in done]
    print(f"{len(done)} judged, {len(todo)} to go", flush=True)

    failures = 0
    with open(dst, "a") as out:
        for i, rec in enumerate(todo):
            r = dict(rec)
            try:
                jp = C.JUDGE_TEMPLATE.format(
                    utterance=rec["utterance"], emotion=rec["emotion"]
                )
                raw = C.anthropic_call(JUDGE_MODEL, jp, 0.0, 8)
                r["judge_raw"] = raw
                r["expressed"] = C.parse_score(raw)
                if r["expressed"] is None:
                    failures += 1
            except Exception as exc:  # noqa: BLE001
                r["error"] = f"{type(exc).__name__}: {exc}"
                failures += 1
                time.sleep(2)
            r["judge_model"] = JUDGE_MODEL
            out.write(json.dumps(r, ensure_ascii=False) + "\n")
            out.flush()
            if (i + 1) % 100 == 0:
                print(f"  {i + 1}/{len(todo)} failures={failures}", flush=True)
    print(f"done. failures={failures}", flush=True)


if __name__ == "__main__":
    main()
