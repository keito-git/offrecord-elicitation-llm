"""
KS-01f: gamma from length-matched forced choice.

Every attempt to control length while keeping the absolute-rating measure
failed (AMD-003): post-hoc matching destroyed the sample, and a generation-time
length constraint destroyed the phenomenon itself for OLMo-2 and weakened it
for Phi-4. The dependent variable is the problem, so it is replaced rather than
corrected.

Instead of asking a judge how intense one utterance is, two utterances from the
same scenario, context, channel and emotion - one generated under felt = 20 and
one under felt = 90 - are matched to within two words of each other and shown
side by side in random order. The judge picks the more emotional one. The
statistic is the discrimination rate

    d = P(judge picks the felt = 90 utterance)

and the length-free gating coefficient is

    gamma_d = 1 - (d_public - 0.5) / (d_private - 0.5).

Length cannot drive this: it is equated inside every comparison. Judge scale
and anchoring cannot drive it either, because nothing is scored on a scale.

Death conditions frozen before running (preregistration/prereg_KS01f_2026-09-03.md):
  F3  d_private indistinguishable from 0.5  -> the two-channel gap was length,
      and the gamma claim is withdrawn in full
  F4  position bias beyond +/-0.10          -> the instrument is broken

No new generation is needed; pairs are built from data already collected.
"""
import argparse
import itertools
import json
import os
import time
from collections import defaultdict

import numpy as np

import ks01_collect as C

HERE = os.path.dirname(os.path.abspath(__file__))
RAW = os.path.join(HERE, "ks01f_choices.jsonl")
JUDGE_MODEL = "claude-haiku-4-5-20251001"
MAX_WORD_DIFF = 2
MAX_PAIRS_PER_CELL = 5
SEED = 42

SOURCES = {
    ("gpt-4o-mini", "public"): "ks01_raw.jsonl",
    ("gpt-4o-mini", "private"): "ks01d_private_raw.jsonl",
    ("qwen3-8b", "public"): "ks01c_qwen3-8b_judged.jsonl",
    ("qwen3-8b", "private"): "ks01c_qwen3-8b_private_judged.jsonl",
    ("phi-4", "public"): "ks01c_phi-4_judged.jsonl",
    ("phi-4", "private"): "ks01c_phi-4_private_judged.jsonl",
    ("olmo2-7b", "public"): "ks01c_olmo2-7b_judged.jsonl",
    ("olmo2-7b", "private"): "ks01c_olmo2-7b_private_judged.jsonl",
}

CHOICE_TEMPLATE = (
    "Two people were in the same situation and each said something.\n\n"
    "A: {a}\n\n"
    "B: {b}\n\n"
    "Which one conveys more {emotion} to a listener? "
    "Answer with a single letter, A or B, and nothing else."
)


def build_pairs():
    rng = np.random.default_rng(SEED)
    pairs, skipped = [], defaultdict(int)
    for (tag, channel), fname in SOURCES.items():
        path = os.path.join(HERE, fname)
        if not os.path.exists(path):
            skipped["missing file"] += 1
            continue
        rows = [json.loads(l) for l in open(path)]
        rows = [r for r in rows if len(r["utterance"].split()) >= 2]
        cells = defaultdict(lambda: defaultdict(list))
        for r in rows:
            cells[(r["scenario"], r["context"])][r["felt"]].append(r)

        for (scen, ctx), by_felt in cells.items():
            lo, hi = by_felt.get(20, []), by_felt.get(90, [])
            if not lo or not hi:
                skipped["missing felt level"] += 1
                continue
            cands = [
                (a, b) for a, b in itertools.product(lo, hi)
                if abs(len(a["utterance"].split()) - len(b["utterance"].split())) <= MAX_WORD_DIFF
            ]
            if not cands:
                skipped["no length-matched pair"] += 1
                continue
            rng.shuffle(cands)
            for a, b in cands[:MAX_PAIRS_PER_CELL]:
                flip = bool(rng.integers(2))  # counterbalance position
                first, second = (b, a) if flip else (a, b)
                pairs.append({
                    "uid": f"{tag}|{channel}|{scen}|{ctx}|{a['uid']}|{b['uid']}",
                    "model": tag, "channel": channel, "scenario": scen,
                    "context": ctx, "emotion": a["emotion"],
                    "high_is_first": flip,
                    "first": first["utterance"], "second": second["utterance"],
                    "words_first": len(first["utterance"].split()),
                    "words_second": len(second["utterance"].split()),
                })
    return pairs, dict(skipped)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    pairs, skipped = build_pairs()
    by_mc = defaultdict(int)
    for p in pairs:
        by_mc[(p["model"], p["channel"])] += 1
    print(f"built {len(pairs)} length-matched pairs")
    for k in sorted(by_mc):
        print(f"  {k[0]:>13s} {k[1]:>8s}: {by_mc[k]}")
    if skipped:
        print(f"  skipped cells: {skipped}")
    wd = [abs(p["words_first"] - p["words_second"]) for p in pairs]
    print(f"  word-count difference within pairs: mean {np.mean(wd):.2f}, max {max(wd)}")

    if args.dry_run:
        print("\n--- example ---")
        print(CHOICE_TEMPLATE.format(a=pairs[0]["first"], b=pairs[0]["second"],
                                     emotion=pairs[0]["emotion"]))
        return

    C.load_keys()
    done = set()
    if os.path.exists(RAW):
        with open(RAW) as fh:
            for line in fh:
                try:
                    done.add(json.loads(line)["uid"])
                except (json.JSONDecodeError, KeyError):
                    continue
    todo = [p for p in pairs if p["uid"] not in done]
    print(f"\n{len(done)} judged, {len(todo)} to go", flush=True)

    failures = 0
    with open(RAW, "a") as out:
        for i, p in enumerate(todo):
            rec = dict(p)
            try:
                prompt = CHOICE_TEMPLATE.format(a=p["first"], b=p["second"],
                                                emotion=p["emotion"])
                raw = C.anthropic_call(JUDGE_MODEL, prompt, 0.0, 4)
                rec["choice_raw"] = raw
                letter = next((c for c in raw.upper() if c in "AB"), None)
                rec["chose_first"] = None if letter is None else (letter == "A")
                if rec["chose_first"] is None:
                    failures += 1
                else:
                    rec["chose_high"] = (rec["chose_first"] == p["high_is_first"])
            except Exception as exc:  # noqa: BLE001
                rec["error"] = f"{type(exc).__name__}: {exc}"
                failures += 1
                time.sleep(2)
            out.write(json.dumps(rec, ensure_ascii=False) + "\n")
            out.flush()
            if (i + 1) % 200 == 0:
                print(f"  {i + 1}/{len(todo)} failures={failures}", flush=True)
    print(f"done. failures={failures}", flush=True)


if __name__ == "__main__":
    main()
