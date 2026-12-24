"""Re-judge the rows a judging pass left unscored.

The judging scripts resume by uid, and a row whose call timed out is written
with an error and no score. Its uid is then in the file, so a plain re-run
skips it and the gap becomes permanent. This pass reads a judged file, finds
rows with no score, re-judges only those, and rewrites the file with the
recovered rows in place. Rows that fail again are left unscored and counted,
never imputed.
"""
import argparse
import json
import os
import shutil
import time

import ks01_collect as C

HERE = os.path.dirname(os.path.abspath(__file__))
JUDGE_MODEL = "claude-haiku-4-5-20251001"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--file", required=True)
    args = ap.parse_args()
    path = os.path.join(HERE, args.file)
    rows = [json.loads(l) for l in open(path) if l.strip()]
    todo = [i for i, r in enumerate(rows) if r.get("expressed") is None]
    print(f"{args.file}: {len(rows)} rows, {len(todo)} unscored", flush=True)
    if not todo:
        return
    C.load_keys()
    fixed = 0
    for k, i in enumerate(todo):
        r = rows[i]
        try:
            jp = C.JUDGE_TEMPLATE.format(utterance=r["utterance"], emotion=r["emotion"])
            raw = C.anthropic_call(JUDGE_MODEL, jp, 0.0, 8)
            score = C.parse_score(raw)
            if score is not None:
                r["judge_raw"] = raw
                r["expressed"] = score
                r.pop("error", None)
                fixed += 1
        except Exception as exc:  # noqa: BLE001
            r["error"] = f"{type(exc).__name__}: {exc}"
            time.sleep(2)
        if (k + 1) % 50 == 0:
            print(f"  {k + 1}/{len(todo)} recovered={fixed}", flush=True)
    shutil.copy(path, path + ".beforerecover")
    with open(path, "w") as fh:
        for r in rows:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")
    left = sum(1 for r in rows if r.get("expressed") is None)
    print(f"recovered {fixed}, still unscored {left} "
          f"({100 * left / len(rows):.2f} per cent)", flush=True)


if __name__ == "__main__":
    main()
