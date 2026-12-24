"""RB-08: wording and temperature robustness for the three open-weight generators
of the paper (same models, bf16, same decoding as ks07_register_server.py except
the varied factor). Writes the prompts; generation runs on the GPU host."""
import json, os
import rb05_scope_gen as G
HERE = os.path.dirname(os.path.abspath(__file__))
GENS = {"qwen3-8b": "Qwen/Qwen3-8B", "phi-4": "microsoft/phi-4", "olmo2-7b": "allenai/OLMo-2-1124-7B-Instruct"}
out = open(os.path.join(HERE, "rb08_jobs.jsonl"), "w")
n = 0
for tag, hf in GENS.items():
    for cond in ("para1", "para2", "temp07"):
        for j in G.jobs_for(cond):
            j = dict(j); j["uid"] = f"{tag}|{j['uid']}"; j["gen_tag"] = tag; j["gen_model"] = hf
            j["api"] = "local"; out.write(json.dumps(j, ensure_ascii=False) + "\n"); n += 1
print(n)
