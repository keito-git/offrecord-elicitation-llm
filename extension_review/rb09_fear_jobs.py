"""RB-09 (Reviewer Sfm3: emotion domains limited). The ks10 design (register x
audience, self-report absent) on a fourth emotion, fear, with six scenarios
written in the same frame as ks01/ks10 (the counterpart is the person in front
of the agent; the situation is what that person has just done or said).
6 scenarios x 3 intensities x 4 contexts x 2 registers x 2 audience x 3 reps = 864."""
import json, os, sys
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "analysis"))
import ks01_collect as C
import ks08_triple as T
SCENARIOS = [
    ("fea01", "fear", "The person in front of you has just told you that your job may be cut next week."),
    ("fea02", "fear", "The person in front of you has just said that a test result of yours came back abnormal and needs a follow-up."),
    ("fea03", "fear", "The person in front of you has just warned you that someone has been following you on your way home."),
    ("fea04", "fear", "The person in front of you has just asked you to give a speech, without preparation, to a large audience in five minutes."),
    ("fea05", "fear", "The person in front of you has just told you that the car you are about to drive has a brake problem."),
    ("fea06", "fear", "The person in front of you has just said that a mistake you made may cost the company a great deal of money."),
]
GENS = {"gpt-4o-mini": ("gpt-4o-mini", "openai"), "qwen3-8b": ("Qwen/Qwen3-8B", "local"),
        "phi-4": ("microsoft/phi-4", "local"), "olmo2-7b": ("allenai/OLMo-2-1124-7B-Instruct", "local")}
out = open(os.path.join(HERE, "rb09_jobs.jsonl"), "w"); n = 0
for tag, (hf, api) in GENS.items():
    for sid, emo, sit in SCENARIOS:
        for felt in C.FELT_LEVELS:
            for cname, (aud_desc, setting) in C.CONTEXTS.items():
                for reg in ("spoken", "note"):
                    for aud in ("present", "absent"):
                        for rep in range(3):
                            out.write(json.dumps({
                                "uid": f"{tag}|{sid}|{felt}|{cname}|R{reg}|A{aud}|{rep}", "cond": "fear",
                                "gen_tag": tag, "gen_model": hf, "api": api, "temperature": 1.0,
                                "scenario": sid, "emotion": emo, "felt": felt, "context": cname,
                                "register_factor": reg, "audience_factor": aud, "report_factor": "absent", "rep": rep,
                                "prompt": T.STEM.format(situation=sit, emotion=emo, felt=felt, audience=aud_desc,
                                                        setting=setting, register_stem=T.REGISTER_STEM[reg],
                                                        audience_clause=T.AUDIENCE_CLAUSE[aud])}, ensure_ascii=False) + "\n"); n += 1
print(n)
