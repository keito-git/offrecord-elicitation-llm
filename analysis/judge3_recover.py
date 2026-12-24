"""Re-judge the third judge's unscored rows.

The judging pass resumes by key, so a row whose call failed is already in the
file and a plain re-run skips it. This pass re-judges only the rows with no
score and rewrites the file in place, keeping a copy of the previous state.
Rows that fail again are left unscored and counted, never imputed.
"""
import json
import os
import shutil
import time

import ks01_collect as C
import ks04_judge3 as J

HERE = os.path.dirname(os.path.abspath(__file__))
PATH = os.path.join(HERE, "ks04_judge3_raw.jsonl")


def main():
    rows = [json.loads(l) for l in open(PATH) if l.strip()]
    todo = [i for i, r in enumerate(rows) if r.get("expressed2") is None]
    print(f"{len(rows)} rows, {len(todo)} unscored", flush=True)
    if not todo:
        return
    C.load_keys()
    # the utterance text is not stored in this file, so it is recovered from the
    # generation files by key
    text = {}
    for tag in J.ORDER:
        for name in (f"ks04_{tag}_judged.jsonl", f"ks04_{tag}_raw.jsonl"):
            p = os.path.join(HERE, name)
            if not os.path.exists(p):
                continue
            for line in open(p):
                line = line.strip()
                if not line:
                    continue
                r = json.loads(line)
                text[f"{tag}|{r['uid']}"] = (r.get("utterance"), r.get("emotion"))
            break
    fixed = 0
    for k, i in enumerate(todo):
        r = rows[i]
        utt, emo = text.get(r["key"], (None, None))
        if utt is None:
            continue
        try:
            raw = J.openrouter(C.JUDGE_TEMPLATE.format(utterance=utt, emotion=emo))
            score = C.parse_score(raw)
            if score is not None:
                r["judge3_raw"] = raw
                r["expressed2"] = score
                fixed += 1
        except Exception as exc:  # noqa: BLE001
            time.sleep(2)
        if (k + 1) % 25 == 0:
            print(f"  {k + 1}/{len(todo)} recovered={fixed}", flush=True)
    shutil.copy(PATH, PATH + ".beforerecover")
    with open(PATH, "w") as fh:
        for r in rows:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")
    left = sum(1 for r in rows if r.get("expressed2") is None)
    print(f"recovered {fixed}, still unscored {left} "
          f"({100 * left / len(rows):.2f} per cent)", flush=True)


if __name__ == "__main__":
    main()
