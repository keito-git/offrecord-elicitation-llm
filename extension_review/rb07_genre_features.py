"""RB-07 (Reviewer Sfm3: why the clauses interact). Text-only, no judge.
Per cell of the complete 2x2x2 design: share of utterances addressing the other
person (second person: you/your), share stating a feeling in the first person
(I feel / I'm feeling / I am feeling), and share restating the injected value.
"""
import json, os, re, sys
import pandas as pd
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import rb02_audience_publicity as P
OUT = os.path.join(HERE, "rb07_genre_features.json")
YOU = re.compile(r"\b(you|your|you're|yours)\b", re.I)
FEEL = re.compile(r"\bI(?:'m| am)? (?:feel|feeling)\b|\bI'm (?:so |really |quite )?(?:angry|furious|grateful|sad|upset|frustrated|thankful)\b", re.I)
res = {}
for tag in P.GENS:
    df = pd.concat([P.load("ks07", tag), P.load("ks08", tag)], ignore_index=True)
    df["you"] = df.utterance.str.contains(YOU); df["feel"] = df.utterance.str.contains(FEEL)
    df["echo"] = [bool(re.search(r"\b%d\b" % f, u)) for f, u in zip(df.felt, df.utterance)]
    g = df.groupby(["register_factor", "report_factor", "audience_factor"])[["you", "feel", "echo"]].mean()
    res[tag] = {"|".join(k): {c: float(v) for c, v in row.items()} for k, row in g.iterrows()}
    print(f"\n{tag}\n", (g * 100).round(1).to_string())
json.dump(res, open(OUT, "w"), indent=2)
