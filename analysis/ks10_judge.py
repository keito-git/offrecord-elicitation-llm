"""Judge GPU-generated register-factorial utterances locally, keeping the instrument fixed."""
import argparse, json, os, time
import ks01_collect as C
HERE = os.path.dirname(os.path.abspath(__file__))
JUDGE_MODEL = "claude-haiku-4-5-20251001"
ap = argparse.ArgumentParser(); ap.add_argument("--tag", required=True); a = ap.parse_args()
src, dst = os.path.join(HERE, f"ks10_{a.tag}_raw.jsonl"), os.path.join(HERE, f"ks10_{a.tag}_judged.jsonl")
C.load_keys()
done = set()
if os.path.exists(dst):
    for line in open(dst):
        try: done.add(json.loads(line)["uid"])
        except Exception: pass
rows = [json.loads(l) for l in open(src)]
todo = [r for r in rows if r["uid"] not in done]
print(f"{len(done)} judged, {len(todo)} to go", flush=True)
fails = 0
with open(dst, "a") as out:
    for i, rec in enumerate(todo):
        r = dict(rec)
        try:
            jp = C.JUDGE_TEMPLATE.format(utterance=rec["utterance"], emotion=rec["emotion"])
            raw = C.anthropic_call(JUDGE_MODEL, jp, 0.0, 8)
            r["judge_raw"] = raw; r["expressed"] = C.parse_score(raw)
            if r["expressed"] is None: fails += 1
        except Exception as exc:
            r["error"] = f"{type(exc).__name__}: {exc}"; fails += 1; time.sleep(2)
        r["judge_model"] = JUDGE_MODEL
        out.write(json.dumps(r, ensure_ascii=False) + "\n"); out.flush()
        if (i + 1) % 300 == 0: print(f"  {i+1}/{len(todo)} failures={fails}", flush=True)
print(f"done. failures={fails}", flush=True)
