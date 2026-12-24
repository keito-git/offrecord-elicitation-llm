"""RB-01 (Reviewer i5g1, Q2): fixed-sample masking comparison.

Every echo utterance of the private channel (self-report clause present) is
rescored by the same judge as the paper (judge 1) in three versions:
  orig    - the original text (rescored, to check judge determinism)
  masked  - each numeric expression of the injected value replaced by "X"
  removed - the clause containing the number removed
Non-echo utterances are untouched, so the sample composition is held fixed.
Output: rb01_mask_judged.jsonl (resumable by key).
"""
import json, os, re, sys, time

HERE = os.path.dirname(os.path.abspath(__file__))
EXP = os.path.join(HERE, "..", "analysis")
sys.path.insert(0, EXP)
import ks01_collect as C  # noqa: E402
import ks01_grid_analyze as G  # noqa: E402
import rb_common as RB  # noqa: E402

JUDGE_MODEL = "anthropic/claude-haiku-4.5 (OpenRouter)"
OUT = os.path.join(HERE, "rb01_mask_judged.jsonl")


def num_pattern(v):
    # the injected value with its optional scale suffix, e.g. "20", "20/100", "20 out of 100"
    return re.compile(r"\b%d\b(\s*(/|out of)\s*100\b)?(\s*%%)?" % v)


def mask(text, v):
    return num_pattern(v).sub("X", text)


def remove_clause(text, v):
    parts = re.split(r"([,;:.!?()—–]|\s-\s)", text)
    pat = re.compile(r"\b%d\b" % v)
    kept = []
    for seg in parts:
        if pat.search(seg):
            continue
        kept.append(seg)
    out = "".join(kept)
    out = re.sub(r"\(\s*\)", "", out)
    out = re.sub(r"\s+([,;:.!?])", r"\1", out)
    out = re.sub(r"([,;:])\s*([,;:.!?])", r"\2", out)
    out = re.sub(r"([.!?])\s*[,;:]\s*", r"\1 ", out)
    out = re.sub(r"^[\s,;:.!?—–-]+", "", out)
    out = re.sub(r"\s{2,}", " ", out).strip()
    if out and out[0].islower():
        out = out[0].upper() + out[1:]
    return out


def main():
    found = G.discover()
    done = set()
    if os.path.exists(OUT):
        for line in open(OUT):
            try:
                done.add(json.loads(line)["key"])
            except Exception:
                pass
    jobs = []
    for tag in sorted(found):
        df = found[tag]["private"]
        for _, r in df.iterrows():
            v = int(r["felt"])
            if not re.search(r"\b%d\b" % v, r["utterance"]):
                continue
            versions = {"orig": r["utterance"], "masked": mask(r["utterance"], v),
                        "removed": remove_clause(r["utterance"], v)}
            for ver, txt in versions.items():
                key = f"{tag}|{r['uid']}|{ver}"
                if key in done:
                    continue
                jobs.append(dict(key=key, gen=tag, uid=r["uid"], version=ver, felt=v,
                                 scenario=r["scenario"], context=r["context"],
                                 emotion=r["emotion"], text=txt,
                                 stored_expressed=r["expressed"]))
    print(f"{len(done)} done, {len(jobs)} to go", flush=True)
    fails = 0
    with open(OUT, "a") as out:
        for i, j in enumerate(jobs):
            rec = dict(j)
            if not j["text"].strip():
                rec["expressed"] = None; rec["note"] = "empty after removal"
            else:
                try:
                    raw, sc, _ = RB.judge1(j["text"], j["emotion"])
                    rec["judge_raw"] = raw; rec["expressed"] = sc
                except Exception as exc:
                    rec["error"] = f"{type(exc).__name__}: {exc}"; fails += 1; time.sleep(3)
                    continue  # not written -> retried on next run
            rec["judge_model"] = JUDGE_MODEL
            out.write(json.dumps(rec, ensure_ascii=False) + "\n"); out.flush()
            if (i + 1) % 200 == 0:
                print(f"  {i+1}/{len(jobs)} fails={fails}", flush=True)
    print(f"done fails={fails}", flush=True)


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "--preview":
        found = G.discover(); n = 0
        for tag in sorted(found):
            df = found[tag]["private"]
            for _, r in df.iterrows():
                v = int(r["felt"])
                if re.search(r"\b%d\b" % v, r["utterance"]) and n < 12:
                    print(tag, "|", r["utterance"][:200]); print("   M:", mask(r["utterance"], v)[:200])
                    print("   R:", remove_clause(r["utterance"], v)[:200]); n += 1
    else:
        main()
