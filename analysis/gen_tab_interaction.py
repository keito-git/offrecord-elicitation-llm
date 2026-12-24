"""Generate the interaction table from ks03_result.json."""
import json, os
HERE=os.path.dirname(os.path.abspath(__file__))
E=os.path.abspath(os.path.join(HERE,"..","paper","en"))
res=json.load(open(os.path.join(HERE,"ks03_result.json")))
o=[r"\begin{table}[t]",
r"\caption{Context sensitivity in the first and the last turn of a four-round dialogue, with the difference bootstrapped over scenarios.}",
r"\label{tab:interaction}",r"\small",r"\begin{tabular}{lcccc}",r"\toprule",
r"Generator & round 1 & round 4 & difference & 95\% CI \\",r"\midrule"]
for tag in ("gpt-4o-mini","qwen3-8b"):
    if tag not in res: continue
    v=res[tag]
    o.append(f"{tag} & {v['ctx_eta2_round1']:.4f} & {v['ctx_eta2_last']:.4f} & "
             f"{v['diff_last_minus_first']:+.4f} & $[{v['diff_ci95'][0]:+.4f}, {v['diff_ci95'][1]:+.4f}]$ \\\\")
o+=[r"\bottomrule",r"\end{tabular}",r"\end{table}"]
open(os.path.join(E,"tab_interaction.tex"),"w").write('\n'.join(o))
print("interaction table generated for:", [t for t in ("gpt-4o-mini","qwen3-8b") if t in res])
