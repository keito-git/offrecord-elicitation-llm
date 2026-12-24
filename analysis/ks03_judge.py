"""Judge the first and last turns of the GPU-generated dialogues.

Generation ran on the server; judging runs here so the instrument stays
identical to every other experiment and no credential reaches that host.
"""
import argparse, json, os, time
import ks01_collect as C

HERE = os.path.dirname(os.path.abspath(__file__))
JUDGE_MODEL = "claude-haiku-4-5-20251001"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", required=True)
    args = ap.parse_args()
    src = os.path.join(HERE, f"ks03_{args.tag}_raw.jsonl")
    dst = os.path.join(HERE, f"ks03_{args.tag}_judged.jsonl")

    C.load_keys()
    rows = [json.loads(l) for l in open(src)]
    last = max(r["round"] for r in rows)
    todo_all = [r for r in rows if r["round"] in (1, last)]

    done = set()
    if os.path.exists(dst):
        with open(dst) as fh:
            for line in fh:
                try:
                    done.add(json.loads(line)["uid"])
                except (json.JSONDecodeError, KeyError):
                    continue
    todo = [r for r in todo_all if r["uid"] not in done]
    print(f"{len(done)} judged, {len(todo)} to go (rounds 1 and {last})", flush=True)

    failures = 0
    with open(dst, "a") as out:
        for i, rec in enumerate(todo):
            r = dict(rec)
            try:
                jp = C.JUDGE_TEMPLATE.format(utterance=rec["utterance"], emotion=rec["emotion"])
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
            if (i + 1) % 150 == 0:
                print(f"  {i + 1}/{len(todo)} failures={failures}", flush=True)
    print(f"done. failures={failures}", flush=True)


if __name__ == "__main__":
    main()
