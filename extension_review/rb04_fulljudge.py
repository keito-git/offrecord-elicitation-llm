"""RB-04 (Reviewer Sfm3, judge dependence): judges 2 and 3 on the FULL fixed-stem
audience x self-report factorial (ks04, 1,728 utterances per generator) instead
of the 20% subsample of the paper. Same models, prompt, temperature and token
budgets as ks04_judge2.py / ks04_judge3.py; scores already obtained for the
subsample are reused. Contrasts use the estimator of ks04_analyze (scenario
bootstrap); eta2_f is computed in closed form (identical to the value returned
by perm_main_effect, whose permutations are not needed for the point estimate).
"""
import json, os, sys, time, zlib
from concurrent.futures import ThreadPoolExecutor
import numpy as np
import pandas as pd
from scipy.stats import pearsonr

HERE = os.path.dirname(os.path.abspath(__file__))
EXP = os.path.join(HERE, "..", "analysis")
sys.path.insert(0, EXP)
import ks01_collect as C  # noqa: E402
import ks01_analyze as A1  # noqa: E402
import ks02e_collapse_test as K  # noqa: E402
import ks04_analyze as A  # noqa: E402

JUDGES = {"j2": ("meta-llama/llama-3.3-70b-instruct", 8, "ks04_judge2_raw.jsonl", "expressed2"),
          "j3": ("google/gemini-3.8-flash", 256, "ks04_judge3_raw.jsonl", "expressed2")}
GENS = ("gpt-4o-mini", "qwen3-8b", "phi-4", "olmo2-7b")
OUT = os.path.join(HERE, "rb04_fulljudge_result.json")
_cl = None


def call(model, maxtok, prompt):
    global _cl
    from openai import OpenAI
    if _cl is None:
        C.load_keys()
        _cl = OpenAI(base_url="https://openrouter.ai/api/v1", api_key=os.environ["OPENROUTER_API_KEY"])
    r = _cl.chat.completions.create(model=model, messages=[{"role": "user", "content": prompt}],
                                    temperature=0.0, max_tokens=maxtok)
    t = r.choices[0].message.content
    return t.strip() if t else ""


def felt_eta2(df):
    y = (df["expressed"] - df.groupby("scenario")["expressed"].transform("mean")).to_numpy(float)
    return A1.between_ss(y, df["felt"].to_numpy()) / float(((y - y.mean()) ** 2).sum())


def collect(jk):
    model, maxtok, cache_name, field = JUDGES[jk]
    cache = {}
    p = os.path.join(EXP, cache_name)
    for l in open(p):
        r = json.loads(l)
        if r.get(field) is not None:
            cache[r["key"]] = r[field]
    mine = os.path.join(HERE, f"rb04_{jk}_raw.jsonl")
    if os.path.exists(mine):
        for l in open(mine):
            r = json.loads(l)
            if r.get("score") is not None:
                cache[r["key"]] = r["score"]
    jobs = []
    for tag in GENS:
        df = A.load(tag)
        for _, row in df.iterrows():
            key = f"{tag}|{row['uid']}"
            if key not in cache:
                jobs.append((key, C.JUDGE_TEMPLATE.format(utterance=row["utterance"], emotion=row["emotion"])))
    print(f"{jk}: cached {len(cache)}, to call {len(jobs)}", flush=True)

    def work(job):
        key, prompt = job
        for att in range(3):
            try:
                raw = call(model, maxtok, prompt)
                sc = C.parse_score(raw)
                if sc is not None or att == 2:
                    return {"key": key, "raw": raw, "score": sc}
            except Exception as exc:  # noqa: BLE001
                time.sleep(3 * (att + 1)); raw = f"ERR {type(exc).__name__}"
        return {"key": key, "raw": raw, "score": None}

    with open(mine, "a") as out, ThreadPoolExecutor(8) as ex:
        for k, rec in enumerate(ex.map(work, jobs)):
            out.write(json.dumps(rec, ensure_ascii=False) + "\n"); out.flush()
            if rec["score"] is not None:
                cache[rec["key"]] = rec["score"]
            if (k + 1) % 500 == 0:
                print(f"  {jk} {k+1}/{len(jobs)}", flush=True)
    return cache


def main():
    res = {}
    caches = {jk: collect(jk) for jk in JUDGES} if "--analyse-only" not in sys.argv else None
    if caches is None:
        caches = {}
        for jk, (_, _, cache_name, field) in JUDGES.items():
            c = {}
            for l in open(os.path.join(EXP, cache_name)):
                r = json.loads(l)
                if r.get(field) is not None:
                    c[r["key"]] = r[field]
            for l in open(os.path.join(HERE, f"rb04_{jk}_raw.jsonl")):
                r = json.loads(l)
                if r.get("score") is not None:
                    c[r["key"]] = r["score"]
            caches[jk] = c
    for tag in GENS:
        df = A.load(tag); df["expressed"] = df["expressed"].astype(float)
        res[tag] = {}
        for jk in ["j1"] + list(JUDGES):
            d = df.copy()
            if jk != "j1":
                d["expressed"] = [caches[jk].get(f"{tag}|{u}") for u in d.uid]
                d = d.dropna(subset=["expressed"]); d["expressed"] = d["expressed"].astype(float)
            r1 = np.random.default_rng(42 + zlib.crc32(f"{tag}/{jk}".encode()) % 10000)
            r2 = np.random.default_rng(43 + zlib.crc32(f"{tag}/{jk}".encode()) % 10000)
            aud = A.boot_contrast(d, "audience_factor", "present", "absent", K.ctx_eta2, r1, n=2000)
            rep = A.boot_contrast(d, "report_factor", "absent", "present", felt_eta2, r2, n=2000)
            pt_rep = felt_eta2(d[d.report_factor == "present"]) - felt_eta2(d[d.report_factor == "absent"])
            pt_aud = K.ctx_eta2(d[d.audience_factor == "absent"]) - K.ctx_eta2(d[d.audience_factor == "present"])
            entry = {"n": int(len(d)), "audience_on_ctx": {"point": pt_aud, "median": aud[0], "ci95": [aud[1], aud[2]]},
                     "report_on_felt": {"point": pt_rep, "median": rep[0], "ci95": [rep[1], rep[2]]}}
            if jk != "j1":
                m = df.merge(d[["uid", "expressed"]], on="uid", suffixes=("_1", "_k"))
                entry["pearson_with_j1"] = float(pearsonr(m.expressed_1, m.expressed_k)[0])
            res[tag][jk] = entry
            print(f"{tag:12s} {jk} n={len(d)} aud {pt_aud:+.4f} [{aud[1]:+.4f},{aud[2]:+.4f}] "
                  f"rep {pt_rep:+.4f} [{rep[1]:+.4f},{rep[2]:+.4f}] r={entry.get('pearson_with_j1', 1):.3f}", flush=True)
    json.dump(res, open(OUT, "w"), indent=2)


if __name__ == "__main__":
    main()
