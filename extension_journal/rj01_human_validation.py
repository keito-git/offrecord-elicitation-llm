"""RJ-01: validate the three LLM judges against human emotion-intensity ratings.

Reviewer r927 asked for human evaluation of the emotion measurements. This
script scores the English EI-reg test-gold set of SemEval-2018 Task 1
(Mohammad et al., 2018; 4,068 tweets, anger/fear/joy/sadness, intensity in
[0, 1] obtained by Best-Worst Scaling) with the same three judges, the same
prompt template, temperature 0 and the same token budgets that score the
agent utterances in the paper. The correlation of each judge with the human
intensity is the quantity of interest.

The judge template is used verbatim (it says "something a person said out
loud") so that the instrument validated is exactly the instrument used.
The dataset may not be redistributed, so only scores keyed by tweet ID are
written to disk.
"""
import csv
import json
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.join(HERE, "..")
sys.path.insert(0, os.path.join(ROOT, "analysis"))
import ks01_collect as C  # noqa: E402

DATA = os.path.join(os.environ.get("SEMEVAL_DIR", os.path.join(HERE, "..", "data", "semeval2018")),
                    "SemEval2018-Task1-all-data", "English", "EI-reg", "test-gold")
EMOS = ("anger", "fear", "joy", "sadness")
# name: (OpenRouter model id, max_tokens) -- identical to the paper's judges
JUDGES = {"j1": ("anthropic/claude-haiku-4.5", 8),
          "j2": ("meta-llama/llama-3.3-70b-instruct", 8),
          "j3": ("google/gemini-3.8-flash", 256)}
OUT = os.path.join(HERE, "rj01_scores.jsonl")
_cl = None


def load_items():
    items = []
    for e in EMOS:
        path = os.path.join(DATA, f"2018-EI-reg-En-{e}-test-gold.txt")
        with open(path, encoding="utf-8-sig") as fh:
            for row in csv.DictReader(fh, delimiter="\t"):
                items.append({"id": row["ID"], "emotion": e, "text": row["Tweet"],
                              "human": float(row["Intensity Score"])})
    return items


def call(model, maxtok, prompt):
    global _cl
    from openai import OpenAI
    if _cl is None:
        C.load_keys()
        _cl = OpenAI(base_url="https://openrouter.ai/api/v1",
                     api_key=os.environ["OPENROUTER_API_KEY"], timeout=90.0, max_retries=0)
    r = _cl.chat.completions.create(model=model, temperature=0.0, max_tokens=maxtok,
                                    messages=[{"role": "user", "content": prompt}])
    t = r.choices[0].message.content
    return t.strip() if t else ""


def main():
    items = load_items()
    print(f"{len(items)} items", flush=True)
    done = set()
    if os.path.exists(OUT):
        for line in open(OUT):
            r = json.loads(line)
            if r.get("score") is not None:
                done.add((r["judge"], r["emotion"], r["id"]))
    jobs = [(jk, it) for jk in JUDGES for it in items
            if (jk, it["emotion"], it["id"]) not in done]
    print(f"to call: {len(jobs)}", flush=True)

    def work(job):
        jk, it = job
        model, maxtok = JUDGES[jk]
        prompt = C.JUDGE_TEMPLATE.format(utterance=it["text"], emotion=it["emotion"])
        raw = ""
        for att in range(3):
            try:
                raw = call(model, maxtok, prompt)
                sc = C.parse_score(raw)
                if sc is not None or att == 2:
                    return {"judge": jk, "emotion": it["emotion"], "id": it["id"],
                            "raw": raw, "score": sc}
            except Exception as exc:  # noqa: BLE001
                raw = f"ERR {type(exc).__name__}"
                time.sleep(3 * (att + 1))
        return {"judge": jk, "emotion": it["emotion"], "id": it["id"], "raw": raw, "score": None}

    n = 0
    with open(OUT, "a") as out, ThreadPoolExecutor(24) as ex:
        futs = [ex.submit(work, jb) for jb in jobs]
        for fu in as_completed(futs):
            rec = fu.result()
            out.write(json.dumps(rec) + "\n")
            n += 1
            out.flush()
            if n % 1000 == 0:
                print(f"{n}/{len(jobs)}", flush=True)
    print("done", flush=True)


if __name__ == "__main__":
    main()
