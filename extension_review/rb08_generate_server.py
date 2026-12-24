"""Run on the GPU host: batched sampling with the decoding of ks07_register_server.py
(do_sample, top_p 1.0, max_new_tokens 90, enable_thinking=False), temperature per job."""
import json, os, sys, torch
from transformers import AutoModelForCausalLM, AutoTokenizer
JOBS, OUT, MODEL = sys.argv[1], sys.argv[2], sys.argv[3]
BS = 32
jobs = [json.loads(l) for l in open(JOBS)]
jobs = [j for j in jobs if j["gen_model"] == MODEL]
done = set()
if os.path.exists(OUT):
    done = {json.loads(l)["uid"] for l in open(OUT) if l.strip()}
todo = [j for j in jobs if j["uid"] not in done]
print(MODEL, len(done), "done", len(todo), "to go", flush=True)
tok = AutoTokenizer.from_pretrained(MODEL, padding_side="left")
if tok.pad_token is None:
    tok.pad_token = tok.eos_token
model = AutoModelForCausalLM.from_pretrained(MODEL, torch_dtype=torch.bfloat16, device_map="cuda").eval()
def render(p):
    msg = [{"role": "user", "content": p}]
    try:
        return tok.apply_chat_template(msg, tokenize=False, add_generation_prompt=True, enable_thinking=False)
    except TypeError:
        return tok.apply_chat_template(msg, tokenize=False, add_generation_prompt=True)
torch.manual_seed(20261121)
with open(OUT, "a") as out:
    for temp in sorted({j["temperature"] for j in todo}):
        sub = [j for j in todo if j["temperature"] == temp]
        for i in range(0, len(sub), BS):
            batch = sub[i:i + BS]
            enc = tok([render(j["prompt"]) for j in batch], return_tensors="pt", padding=True).to("cuda")
            with torch.no_grad():
                o = model.generate(**enc, do_sample=True, temperature=temp, top_p=1.0, max_new_tokens=90, pad_token_id=tok.pad_token_id)
            for j, seq in zip(batch, o):
                r = dict(j); r["utterance"] = tok.decode(seq[enc["input_ids"].shape[1]:], skip_special_tokens=True).strip()
                out.write(json.dumps(r, ensure_ascii=False) + "\n")
            out.flush()
            print(f"  T={temp} {i+len(batch)}/{len(sub)}", flush=True)
print("GEN_DONE", MODEL, flush=True)
