"""Generate (gpt-4o-mini, OpenAI) and/or judge (judge 1) the RB-09 fear jobs."""
import json, os, sys, time
from concurrent.futures import ThreadPoolExecutor
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "analysis"))
import ks01_collect as C
import rb_common as RB
C.load_keys()
DST = os.path.join(HERE, "rb09_judged.jsonl")
src = sys.argv[1]
rows = [json.loads(l) for l in open(src)]
done = {json.loads(l)["uid"] for l in open(DST)} if os.path.exists(DST) else set()
todo = [r for r in rows if r["uid"] not in done and (r["api"] == "openai" or "utterance" in r)]
print(len(todo), "to go", flush=True)
def work(r):
    r = dict(r)
    for a in range(4):
        try:
            if "utterance" not in r:
                r["utterance"] = C.openai_call(r["gen_model"], r["prompt"], 1.0, 120)
            if len(r["utterance"].strip()) < 5:
                return None
            raw, sc, _ = RB.judge1(r["utterance"], r["emotion"])
            if sc is not None:
                return dict(r, judge_raw=raw, expressed=sc, judge_model=RB.JUDGE1_OR)
        except Exception:
            time.sleep(3 * (a + 1))
    return None
with open(DST, "a") as out, ThreadPoolExecutor(8) as ex:
    for rec in ex.map(work, todo):
        if rec:
            out.write(json.dumps(rec, ensure_ascii=False) + "\n"); out.flush()
print("JUDGE_DONE", flush=True)
