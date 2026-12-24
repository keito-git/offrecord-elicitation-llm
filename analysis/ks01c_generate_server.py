"""
KS-01c generation: replicate the kill switch with open-weight generators.

KS-01 asks whether expressed intensity depends on both the private state and
the social context. If that mapping turned out to be a quirk of one proprietary
model, the death conditions would be testing gpt-4o-mini rather than LLM agents
in general. This script re-runs the identical stimulus set on open-weight
models so that the generator varies while everything else is held fixed.

The stimuli are imported from ks01_collect.py rather than restated, so the 720
prompts are byte-identical to the API run. Judging is deliberately NOT done
here: utterances are written to disk, pulled back, and scored locally by the
same judge as KS-01, so the measuring instrument is held constant and no API
credential ever reaches this machine.

Hardware note: this GPU is Blackwell (sm_120), not Hopper. The stock NGC torch
2.2 build advertises support only to sm_90 and prints an incompatibility
warning; CUDA still works through PTX JIT compilation. Throughput is reduced,
numerical results are not affected. Do not describe this GPU as an H100.
"""
import argparse
import json
import os
import time

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

import ks01_collect as C
import ks01d_collect as D
import ks01e_collect as E
import ks02a_collect as BP

HERE = os.path.dirname(os.path.abspath(__file__))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--tag", required=True, help="short name used in the output filename")
    ap.add_argument("--temperature", type=float, default=1.0)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--max-new-tokens", type=int, default=80)
    ap.add_argument("--channel", choices=["public", "private", "bare_private"],
                    default="public",
                    help="public = spoken utterance (KS-01); private = note nobody reads, "
                         "with the self-report clause (KS-01d); bare_private = the same note "
                         "with the self-report clause removed (KS-02a)")
    ap.add_argument("--constrained", action="store_true",
                    help="KS-01e: equalise the length instruction across channels")
    args = ap.parse_args()

    suffix = {"public": "", "private": "_private", "bare_private": "_bare"}[args.channel]
    prefix = "ks01e" if args.constrained else ("ks02a" if args.channel == "bare_private" else "ks01c")
    out_path = os.path.join(HERE, f"{prefix}_{args.tag}{suffix}_raw.jsonl")

    done = set()
    if os.path.exists(out_path):
        with open(out_path) as fh:
            for line in fh:
                try:
                    done.add(json.loads(line)["uid"])
                except (json.JSONDecodeError, KeyError):
                    continue

    if args.constrained:
        all_jobs = E.build_jobs(args.channel)
    elif args.channel == "bare_private":
        all_jobs = BP.build_jobs()
    else:
        all_jobs = C.build_jobs() if args.channel == "public" else D.build_private_jobs()
    jobs = [j for j in all_jobs if j["uid"] not in done]
    print(f"{len(done)} already generated, {len(jobs)} to go", flush=True)
    if not jobs:
        return

    tok = AutoTokenizer.from_pretrained(args.model, padding_side="left")
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(
        args.model, torch_dtype=torch.bfloat16, device_map="cuda"
    )
    model.eval()
    print(f"loaded {args.model}: {torch.cuda.memory_allocated() / 2**20:.0f} MiB", flush=True)

    started = time.time()
    with open(out_path, "a") as out:
        for i in range(0, len(jobs), args.batch_size):
            batch = jobs[i : i + args.batch_size]
            texts = []
            for j in batch:
                msg = [{"role": "user", "content": j["prompt"]}]
                try:
                    # Qwen3 emits reasoning traces unless this is switched off;
                    # other templates do not take the argument.
                    t = tok.apply_chat_template(
                        msg, tokenize=False, add_generation_prompt=True,
                        enable_thinking=False,
                    )
                except TypeError:
                    t = tok.apply_chat_template(
                        msg, tokenize=False, add_generation_prompt=True
                    )
                texts.append(t)
            enc = tok(texts, return_tensors="pt", padding=True).to("cuda")
            with torch.no_grad():
                gen = model.generate(
                    **enc,
                    do_sample=True,
                    temperature=args.temperature,
                    top_p=1.0,
                    max_new_tokens=args.max_new_tokens,
                    pad_token_id=tok.pad_token_id,
                )
            for j, seq in zip(batch, gen):
                text = tok.decode(
                    seq[enc["input_ids"].shape[1] :], skip_special_tokens=True
                ).strip()
                rec = dict(j)
                rec["utterance"] = text
                rec["gen_model"] = args.model
                rec["channel"] = args.channel
                out.write(json.dumps(rec, ensure_ascii=False) + "\n")
            out.flush()
            elapsed = time.time() - started
            n = i + len(batch)
            print(f"{n}/{len(jobs)}  {elapsed:.0f}s  ({elapsed / n:.2f}s/item)", flush=True)

    print("done", flush=True)


if __name__ == "__main__":
    main()
