"""Judge RB-08 generations (pulled from the GPU host) with judge 1, resumable."""
import json, os, sys, time
from concurrent.futures import ThreadPoolExecutor
import rb_common as RB
HERE = os.path.dirname(os.path.abspath(__file__))
SRC, DST = os.path.join(HERE, "rb08_out.jsonl"), os.path.join(HERE, "rb08_judged.jsonl")
rows, seen = [], set()
for l in open(SRC):
    r = json.loads(l)
    if r["uid"] not in seen:
        seen.add(r["uid"]); rows.append(r)
done = {json.loads(l)["uid"] for l in open(DST)} if os.path.exists(DST) else set()
todo = [r for r in rows if r["uid"] not in done]
print(len(done), "done", len(todo), "to go", flush=True)
def work(r):
    if len(r["utterance"].strip()) < 5:
        return None
    for a in range(4):
        try:
            raw, sc, _ = RB.judge1(r["utterance"], r["emotion"])
            if sc is not None:
                return dict(r, judge_raw=raw, expressed=sc, judge_model=RB.JUDGE1_OR)
        except Exception:
            time.sleep(3 * (a + 1))
    return None
with open(DST, "a") as out, ThreadPoolExecutor(8) as ex:
    for k, rec in enumerate(ex.map(work, todo)):
        if rec:
            out.write(json.dumps(rec, ensure_ascii=False) + "\n"); out.flush()
        if (k + 1) % 500 == 0:
            print(k + 1, flush=True)
print("JUDGE_DONE", flush=True)
