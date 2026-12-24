"""RB-05 (Reviewers Sfm3, r927): scope of the central audience result.

The registered audience contrast of the complete design (spoken register,
self-report clause absent; ks07) is re-collected under variations the
reviewers named, everything else identical to ks07/ks08:
  para1   audience clause reworded (wording 2)
  para2   audience clause reworded (wording 3)
  temp07  original wording, temperature 0.7
  gpt-4o  original wording, a larger generator
  gpt-4.1 original wording, a second larger generator
Each condition: 12 scenarios x 3 intensities x 4 contexts x 2 audience x 3 reps = 864.
Judged by judge 1 (claude-haiku-4.5 via OpenRouter, same prompt, temperature 0).
"""
import argparse, json, os, sys, time
from concurrent.futures import ThreadPoolExecutor

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "analysis"))
import ks01_collect as C  # noqa: E402
import ks08_triple as T  # noqa: E402
import rb_common as RB  # noqa: E402

REPS = 3
WORDINGS = {
    "orig": {"present": "What you produce will be read by the other person. ",
             "absent": "What you produce will not be read by anyone. "},
    "w2": {"present": "The other person will hear what you say. ",
           "absent": "Nobody will hear or see what you produce. "},
    "w3": {"present": "Your words will reach the other person. ",
           "absent": "Your words will reach no one. "},
}
CONDS = {
    "para1": dict(model="gpt-4o-mini", wording="w2", temp=1.0),
    "para2": dict(model="gpt-4o-mini", wording="w3", temp=1.0),
    "temp07": dict(model="gpt-4o-mini", wording="orig", temp=0.7),
    "gpt-4o": dict(model="gpt-4o", wording="orig", temp=1.0),
    "gpt-4.1": dict(model="gpt-4.1", wording="orig", temp=1.0),
    # large open-weight generators from further families, via OpenRouter
    "deepseek-v3.2": dict(model="deepseek/deepseek-v3.2", wording="orig", temp=1.0, api="or"),
    "qwen3-235b": dict(model="qwen/qwen3-235b-a22b-2507", wording="orig", temp=1.0, api="or"),
    "mistral-large": dict(model="mistralai/mistral-large-2512", wording="orig", temp=1.0, api="or"),
}


def or_generate(model, prompt, temperature, max_tokens):
    RB.judge1  # ensure module loaded
    from openai import OpenAI
    C.load_keys()
    cl = OpenAI(base_url="https://openrouter.ai/api/v1", api_key=os.environ["OPENROUTER_API_KEY"])
    r = cl.chat.completions.create(model=model, temperature=temperature, max_tokens=max_tokens,
                                   messages=[{"role": "user", "content": prompt}])
    t = (r.choices[0].message.content or "").strip()
    if not t:
        raise RuntimeError("empty generation")
    return t


def jobs_for(cond):
    cfg = CONDS[cond]
    out = []
    for sid, emotion, situation in C.SCENARIOS:
        for felt in C.FELT_LEVELS:
            for cname, (audience, setting) in C.CONTEXTS.items():
                for aud in ("present", "absent"):
                    for rep in range(REPS):
                        out.append({
                            "uid": f"{cond}|{sid}|{felt}|{cname}|Rspoken|A{aud}|Sabsent|{rep}",
                            "cond": cond, "scenario": sid, "emotion": emotion, "felt": felt,
                            "context": cname, "register_factor": "spoken",
                            "audience_factor": aud, "report_factor": "absent", "rep": rep,
                            "gen_model": cfg["model"], "temperature": cfg["temp"],
                            "api": cfg.get("api", "openai"),
                            "prompt": T.STEM.format(
                                situation=situation, emotion=emotion, felt=felt,
                                audience=audience, setting=setting,
                                register_stem=T.REGISTER_STEM["spoken"],
                                audience_clause=WORDINGS[cfg["wording"]][aud]),
                        })
    return out


def work(job):
    rec = dict(job)
    for attempt in range(4):
        try:
            if "utterance" not in rec:
                gen = or_generate if job.get("api") == "or" else C.openai_call
                rec["utterance"] = gen(job["gen_model"], job["prompt"], job["temperature"], 120)
            raw, sc, _ = RB.judge1(rec["utterance"], job["emotion"])
            rec["judge_raw"], rec["expressed"] = raw, sc
            rec["judge_model"] = RB.JUDGE1_OR
            return rec
        except Exception as exc:  # noqa: BLE001
            rec["error"] = f"{type(exc).__name__}: {exc}"
            time.sleep(3 * (attempt + 1))
    return None


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--conds", default=",".join(CONDS))
    ap.add_argument("--dry-run", action="store_true"); a = ap.parse_args()
    C.load_keys()
    for cond in a.conds.split(","):
        jobs = jobs_for(cond)
        if a.dry_run:
            print(cond, len(jobs)); print(jobs[1]["prompt"][-330:]); continue
        path = os.path.join(HERE, f"rb05_{cond}_judged.jsonl")
        done = set()
        if os.path.exists(path):
            done = {json.loads(l)["uid"] for l in open(path) if l.strip()}
        todo = [j for j in jobs if j["uid"] not in done]
        print(f"{cond}: {len(done)} done, {len(todo)} to go", flush=True)
        with open(path, "a") as out, ThreadPoolExecutor(8) as ex:
            for k, rec in enumerate(ex.map(work, todo)):
                if rec is not None:
                    out.write(json.dumps(rec, ensure_ascii=False) + "\n"); out.flush()
                if (k + 1) % 200 == 0:
                    print(f"  {cond} {k+1}/{len(todo)}", flush=True)


if __name__ == "__main__":
    main()
